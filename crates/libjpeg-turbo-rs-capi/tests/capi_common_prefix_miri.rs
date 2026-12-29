//! P4-196 (#616) under Miri (32-bit and 64-bit): generic `jpeg_abort` and
//! `jpeg_destroy` must dispatch on `cinfo->is_decompressor` at its real
//! target-pointer-width offset, never on a 64-bit literal byte 32.
//!
//! Why this exists alongside `capi_p4_196_common_dispatch.rs`: that suite also
//! exercises full compression reuse through `jpeg_mem_dest` and spawns `djpeg`
//! when available. This suite isolates the common-prefix `jpeg_abort` and
//! `jpeg_destroy` teardown paths using only caller-owned `Box::into_raw`
//! allocations and zero external processes so both 64-bit and 32-bit Miri
//! (`--target i686-unknown-linux-gnu`) interpret all four cases directly on
//! every pull request.
//!
//! Both `jpeg_abort` tests drive the object out of its start state first
//! (`CSTATE_SCANNING` for the compressor, `DSTATE_INHEADER` for the headerless
//! suspended decompressor) and assert that `jpeg_abort` restores the start
//! state, so a no-op or mis-dispatched `jpeg_abort` always fails.

use std::ffi::{c_int, c_long, c_void};
use std::mem::ManuallyDrop;

use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg_CreateCompress, jpeg_CreateDecompress, jpeg_abort, jpeg_destroy, jpeg_read_header,
    jpeg_set_defaults, jpeg_start_compress, jpeg_std_error, JpegCompressPublic,
    JpegDecompressPublic, JpegDestinationMgr, JpegErrorMgr, JpegSourceMgr,
};

const JPEG_LIB_VERSION: c_int = 80;
const CSTATE_START: c_int = 100;
const CSTATE_SCANNING: c_int = 101;
const DSTATE_START: c_int = 200;
const DSTATE_INHEADER: c_int = 201;
const JPEG_SUSPENDED: c_int = 0;
const JCS_RGB: c_int = 2;

#[repr(C)]
union CommonObject {
    compress: ManuallyDrop<JpegCompressPublic>,
    decompress: ManuallyDrop<JpegDecompressPublic>,
}

unsafe extern "C" fn noop_init_destination(_cinfo: *mut c_void) {}
unsafe extern "C" fn noop_empty_output_buffer(_cinfo: *mut c_void) -> c_int {
    1
}
unsafe extern "C" fn noop_term_destination(_cinfo: *mut c_void) {}

unsafe extern "C" fn noop_init_source(_cinfo: *mut c_void) {}
unsafe extern "C" fn suspending_fill_input_buffer(_cinfo: *mut c_void) -> c_int {
    0
}
unsafe extern "C" fn noop_skip_input_data(_cinfo: *mut c_void, _num_bytes: c_long) {}
unsafe extern "C" fn noop_resync_to_restart(_cinfo: *mut c_void, _desired: c_int) -> c_int {
    0
}
unsafe extern "C" fn noop_term_source(_cinfo: *mut c_void) {}

/// Owns a heap-allocated `CommonObject`, `JpegErrorMgr`, and optional
/// destination/source manager strictly via raw pointers so no Rust reference
/// is ever live across a C-ABI call.
struct RawCommon {
    obj: *mut CommonObject,
    err: *mut JpegErrorMgr,
    dest: *mut JpegDestinationMgr,
    src: *mut JpegSourceMgr,
}

impl RawCommon {
    /// Compressor configured with non-zero dimensions and transitioned into
    /// `CSTATE_SCANNING` (`101`) via `jpeg_start_compress`.
    fn new_scanning_compressor() -> Self {
        let obj: *mut CommonObject = Box::into_raw(Box::new(unsafe { std::mem::zeroed() }));
        let err: *mut JpegErrorMgr = Box::into_raw(Box::new(unsafe { std::mem::zeroed() }));
        let dest: *mut JpegDestinationMgr = Box::into_raw(Box::new(JpegDestinationMgr {
            next_output_byte: std::ptr::null_mut(),
            free_in_buffer: 0,
            init_destination: Some(noop_init_destination),
            empty_output_buffer: Some(noop_empty_output_buffer),
            term_destination: Some(noop_term_destination),
        }));
        unsafe {
            let c: *mut JpegCompressPublic = std::ptr::addr_of_mut!((*obj).compress).cast();
            (*c).err = jpeg_std_error(err);
            jpeg_CreateCompress(
                c.cast::<c_void>(),
                JPEG_LIB_VERSION,
                std::mem::size_of::<JpegCompressPublic>(),
            );
            // Set non-zero image dimensions: on 32-bit targets `image_height`
            // occupies byte 32, where the old P4-196 bug read `is_decompressor`.
            (*c).image_width = 64;
            (*c).image_height = 48;
            (*c).input_components = 3;
            (*c).in_color_space = JCS_RGB;
            (*c).dest = dest;
            jpeg_set_defaults(c.cast::<c_void>());
            jpeg_start_compress(c.cast::<c_void>(), 1);
            assert_eq!(
                (*c).global_state,
                CSTATE_SCANNING,
                "compressor must enter CSTATE_SCANNING before abort/destroy"
            );
        }
        Self {
            obj,
            err,
            dest,
            src: std::ptr::null_mut(),
        }
    }

    /// Headerless decompressor suspended inside `jpeg_read_header`, sitting in
    /// `DSTATE_INHEADER` (`201`) with `image_height == 0`.
    fn new_suspended_headerless_decompressor() -> Self {
        let obj: *mut CommonObject = Box::into_raw(Box::new(unsafe { std::mem::zeroed() }));
        let err: *mut JpegErrorMgr = Box::into_raw(Box::new(unsafe { std::mem::zeroed() }));
        let src: *mut JpegSourceMgr = Box::into_raw(Box::new(JpegSourceMgr {
            next_input_byte: std::ptr::null(),
            bytes_in_buffer: 0,
            init_source: Some(noop_init_source),
            fill_input_buffer: Some(suspending_fill_input_buffer),
            skip_input_data: Some(noop_skip_input_data),
            resync_to_restart: Some(noop_resync_to_restart),
            term_source: Some(noop_term_source),
        }));
        unsafe {
            let d: *mut JpegDecompressPublic = std::ptr::addr_of_mut!((*obj).decompress).cast();
            (*d).err = jpeg_std_error(err);
            jpeg_CreateDecompress(
                d.cast::<c_void>(),
                JPEG_LIB_VERSION,
                std::mem::size_of::<JpegDecompressPublic>(),
            );
            (*d).src = src;
            // Suspend before SOF so `image_height` stays 0 (on 32-bit targets
            // byte 32 is 0, where the old P4-196 bug read `is_decompressor`)
            // while `global_state` leaves `DSTATE_START` for `DSTATE_INHEADER`.
            let rc: c_int = jpeg_read_header(d.cast::<c_void>(), 1);
            assert_eq!(rc, JPEG_SUSPENDED);
            assert_eq!((*d).image_height, 0);
            assert_eq!(
                (*d).global_state,
                DSTATE_INHEADER,
                "suspended decompressor must sit in DSTATE_INHEADER before abort/destroy"
            );
        }
        Self {
            obj,
            err,
            dest: std::ptr::null_mut(),
            src,
        }
    }

    fn as_common_ptr(&self) -> *mut c_void {
        self.obj.cast::<c_void>()
    }

    fn compress_ptr(&self) -> *const JpegCompressPublic {
        unsafe { std::ptr::addr_of!((*self.obj).compress).cast() }
    }

    fn decompress_ptr(&self) -> *const JpegDecompressPublic {
        unsafe { std::ptr::addr_of!((*self.obj).decompress).cast() }
    }
}

impl Drop for RawCommon {
    fn drop(&mut self) {
        unsafe {
            if !self.dest.is_null() {
                drop(Box::from_raw(self.dest));
            }
            if !self.src.is_null() {
                drop(Box::from_raw(self.src));
            }
            drop(Box::from_raw(self.obj));
            drop(Box::from_raw(self.err));
        }
    }
}

#[test]
fn jpeg_abort_dispatches_configured_compressor_at_every_pointer_width() {
    let raw: RawCommon = RawCommon::new_scanning_compressor();
    unsafe {
        jpeg_abort(raw.as_common_ptr());
        let c: *const JpegCompressPublic = raw.compress_ptr();
        assert_eq!(
            (*c).global_state, CSTATE_START,
            "configured compressor must transition from CSTATE_SCANNING to CSTATE_START (100), not DSTATE_START (200)"
        );
        assert_eq!((*c).is_decompressor, 0);
        assert!(!(*c).mem.is_null());
        jpeg_destroy(raw.as_common_ptr());
    }
}

#[test]
fn jpeg_abort_dispatches_headerless_decompressor_at_every_pointer_width() {
    let raw: RawCommon = RawCommon::new_suspended_headerless_decompressor();
    unsafe {
        jpeg_abort(raw.as_common_ptr());
        let d: *const JpegDecompressPublic = raw.decompress_ptr();
        assert_eq!(
            (*d).global_state, DSTATE_START,
            "headerless decompressor must transition from DSTATE_INHEADER to DSTATE_START (200), not CSTATE_START (100)"
        );
        assert_eq!((*d).is_decompressor, 1);
        assert!(!(*d).mem.is_null());
        jpeg_destroy(raw.as_common_ptr());
    }
}

#[test]
fn jpeg_destroy_tears_down_configured_compressor_at_every_pointer_width() {
    let raw: RawCommon = RawCommon::new_scanning_compressor();
    unsafe {
        jpeg_destroy(raw.as_common_ptr());
        let c: *const JpegCompressPublic = raw.compress_ptr();
        assert_eq!((*c).global_state, 0);
        assert!((*c).mem.is_null());
        assert!((*c).master.is_null());
    }
}

#[test]
fn jpeg_destroy_tears_down_headerless_decompressor_at_every_pointer_width() {
    let raw: RawCommon = RawCommon::new_suspended_headerless_decompressor();
    unsafe {
        jpeg_destroy(raw.as_common_ptr());
        let d: *const JpegDecompressPublic = raw.decompress_ptr();
        assert_eq!((*d).global_state, 0);
        assert!((*d).mem.is_null());
        assert!((*d).master.is_null());
    }
}

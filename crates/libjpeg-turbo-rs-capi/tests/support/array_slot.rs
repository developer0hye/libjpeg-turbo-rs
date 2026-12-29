//! Shared by the P4-194 suites: make one `alloc_sarray` / `alloc_barray`
//! call, or request one virtual array and realize it, on a fresh object, and
//! report whether the caller's `error_exit` ran, with which code and
//! `msg_parm.i[0]`.
//!
//! The error handler records the code and returns, which libjpeg's contract
//! does not allow; the shim's raise helpers tolerate it, and [`call`] then
//! also asserts that an allocating slot returned NULL rather than carrying
//! on. Objects and error managers are held through raw pointers from
//! `Box::into_raw`, so no Rust reference is live across a call into the shim.

use std::cell::Cell;
use std::ffi::{c_int, c_void};

use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg_CreateCompress, jpeg_CreateDecompress, jpeg_destroy_compress, jpeg_destroy_decompress,
    jpeg_std_error, JpegCompressPublic, JpegDecompressPublic, JpegErrorMgr,
};
use libjpeg_turbo_rs_capi::memmgr::JpegMemoryMgr;

/// The version the create guard expects (P4-110).
const JPEG_LIB_VERSION: c_int = 80;

/// What `msg_parm.i[0]` holds before every call. No raise writes it, so a
/// raise that should carry a parameter and does not shows; and a raise
/// without one (`ERREXIT`, not `ERREXIT1`) leaves it, as stock's does.
/// `examples/memmgr_array_guard_oracle.c` sets the same value.
pub const PARM_SENTINEL: c_int = -0x5EED;

thread_local! {
    static FIRED: Cell<u32> = const { Cell::new(0) };
    static MSG_CODE: Cell<c_int> = const { Cell::new(0) };
    static PARM0: Cell<c_int> = const { Cell::new(0) };
}

/// Records the first raise's code and `msg_parm.i[0]`, counts every raise,
/// and returns.
unsafe extern "C" fn recording_error_exit(cinfo: *mut c_void) {
    // SAFETY: the shim calls this with the object whose leading `err` field
    // points at a live `JpegErrorMgr`; only that is read.
    unsafe {
        let err_ptr: *mut JpegErrorMgr = (cinfo as *const *mut JpegErrorMgr).read();
        let fired: u32 = FIRED.with(|f| f.get());
        FIRED.with(|f| f.set(fired + 1));
        if fired > 0 {
            return;
        }
        MSG_CODE.with(|c| c.set(std::ptr::addr_of!((*err_ptr).msg_code).read()));
        let parm: *const u8 = std::ptr::addr_of!((*err_ptr).msg_parm) as *const u8;
        let mut bytes: [u8; std::mem::size_of::<c_int>()] = Default::default();
        std::ptr::copy_nonoverlapping(parm, bytes.as_mut_ptr(), bytes.len());
        PARM0.with(|p| p.set(c_int::from_ne_bytes(bytes)));
    }
}

/// What one slot call did.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    /// `error_exit` ran once, with this code and `msg_parm.i[0]`; an
    /// allocating slot then returned NULL.
    Raised { code: c_int, parm: c_int },
    /// No `error_exit`. For `alloc_sarray` / `alloc_barray`, whether the
    /// returned array is NULL; for a virtual array, whether the control block
    /// `request_virt_*` returned is NULL, `realize_virt_arrays` having
    /// returned.
    Returned { is_null: bool },
}

/// Which slot to call.
#[derive(Clone, Copy, Debug)]
pub enum Slot {
    Sarray,
    Barray,
    /// `request_virt_sarray(pool, FALSE, width, rows, 1)`, then
    /// `realize_virt_arrays`, which allocates it through the `alloc_sarray`
    /// logic.
    VirtSarray,
    /// The same for `request_virt_barray`.
    VirtBarray,
}

/// Which kind of object to call it on. The kind decides which mirror
/// `data_precision` is read from (P4-196), so both are exercised.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    Decompress,
    Compress,
}

/// The pointer-sized row type both slots return arrays of.
type Row = *mut c_void;

/// Write [`PARM_SENTINEL`] into `msg_parm.i[0]` and clear the recorder.
///
/// # Safety
/// `err` must point at a live `JpegErrorMgr`.
unsafe fn arm(err: *mut JpegErrorMgr) {
    FIRED.with(|f| f.set(0));
    MSG_CODE.with(|c| c.set(0));
    PARM0.with(|p| p.set(0));
    let bytes: [u8; std::mem::size_of::<c_int>()] = PARM_SENTINEL.to_ne_bytes();
    // SAFETY: `err` is live, and `msg_parm` is at least `sizeof(int)` bytes.
    unsafe {
        let parm: *mut u8 = std::ptr::addr_of_mut!((*err).msg_parm) as *mut u8;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), parm, bytes.len());
    }
}

/// Call `slot` once on a fresh object of `kind` at `precision`, with the
/// given pool and dimensions, and report what happened.
pub fn call(
    kind: Kind,
    precision: c_int,
    slot: Slot,
    pool_id: c_int,
    width: u32,
    rows: u32,
) -> Outcome {
    let err: *mut JpegErrorMgr = Box::into_raw(Box::new(unsafe { std::mem::zeroed() }));
    // SAFETY: a zeroed error manager filled in by `jpeg_std_error`, with the
    // handler replaced before any object refers to it.
    unsafe {
        jpeg_std_error(err);
        (*err).error_exit = Some(recording_error_exit);
    }
    let (cinfo, destroy): (*mut c_void, unsafe extern "C" fn(*mut c_void)) = match kind {
        Kind::Decompress => {
            let object: *mut JpegDecompressPublic =
                Box::into_raw(Box::new(unsafe { std::mem::zeroed() }));
            // SAFETY: a zeroed mirror of the declared size, with `err` set.
            unsafe {
                (*object).err = err;
                jpeg_CreateDecompress(
                    object as *mut c_void,
                    JPEG_LIB_VERSION,
                    std::mem::size_of::<JpegDecompressPublic>(),
                );
                (*object).data_precision = precision;
            }
            (object as *mut c_void, jpeg_destroy_decompress)
        }
        Kind::Compress => {
            let object: *mut JpegCompressPublic =
                Box::into_raw(Box::new(unsafe { std::mem::zeroed() }));
            // SAFETY: as above. The frame size is set as a configured
            // compressor has it (rdppm reads it before allocating).
            unsafe {
                (*object).err = err;
                jpeg_CreateCompress(
                    object as *mut c_void,
                    JPEG_LIB_VERSION,
                    std::mem::size_of::<JpegCompressPublic>(),
                );
                (*object).image_width = 227;
                (*object).image_height = 149;
                (*object).input_components = 3;
                (*object).data_precision = precision;
            }
            (object as *mut c_void, jpeg_destroy_compress)
        }
    };
    // Both mirrors put `mem` right after `err`.
    // SAFETY: `jpeg_Create*` installed the manager.
    let mem: *mut JpegMemoryMgr = unsafe { (cinfo as *const *mut JpegMemoryMgr).add(1).read() };
    assert!(!mem.is_null(), "jpeg_Create* installed no memory manager");

    // SAFETY: `err` is live; the slots are the shim's own, called with the
    // object they were installed on. A virtual array's control block is only
    // compared with NULL, never dereferenced here.
    let (returned, is_allocating_slot): (Row, bool) = unsafe {
        arm(err);
        match slot {
            Slot::Sarray => {
                let alloc = (*mem).alloc_sarray.expect("alloc_sarray in the vtable");
                (alloc(cinfo, pool_id, width, rows) as Row, true)
            }
            Slot::Barray => {
                let alloc = (*mem).alloc_barray.expect("alloc_barray in the vtable");
                (alloc(cinfo, pool_id, width, rows) as Row, true)
            }
            Slot::VirtSarray => {
                let request = (*mem)
                    .request_virt_sarray
                    .expect("request_virt_sarray in the vtable");
                let control: Row = request(cinfo, pool_id, 0, width, rows, 1) as Row;
                realize(mem, cinfo);
                (control, false)
            }
            Slot::VirtBarray => {
                let request = (*mem)
                    .request_virt_barray
                    .expect("request_virt_barray in the vtable");
                let control: Row = request(cinfo, pool_id, 0, width, rows, 1) as Row;
                realize(mem, cinfo);
                (control, false)
            }
        }
    };
    let fired: u32 = FIRED.with(|f| f.get());
    let outcome: Outcome = if fired == 0 {
        Outcome::Returned {
            is_null: returned.is_null(),
        }
    } else {
        assert_eq!(fired, 1, "error_exit ran {fired} times for one call");
        assert!(
            !is_allocating_slot || returned.is_null(),
            "{slot:?}({width}, {rows}) raised and then returned a non-NULL array: the shim \
             carried on after its own error"
        );
        Outcome::Raised {
            code: MSG_CODE.with(|c| c.get()),
            parm: PARM0.with(|p| p.get()),
        }
    };

    // SAFETY: created above and destroyed once; the error manager outlives it.
    unsafe {
        destroy(cinfo);
        match kind {
            Kind::Decompress => drop(Box::from_raw(cinfo as *mut JpegDecompressPublic)),
            Kind::Compress => drop(Box::from_raw(cinfo as *mut JpegCompressPublic)),
        }
        drop(Box::from_raw(err));
    }
    outcome
}

/// Call the manager's `realize_virt_arrays` slot.
///
/// # Safety
/// `mem` is the manager installed on `cinfo`.
unsafe fn realize(mem: *mut JpegMemoryMgr, cinfo: *mut c_void) {
    // SAFETY: the caller's contract.
    unsafe {
        let realize = (*mem)
            .realize_virt_arrays
            .expect("realize_virt_arrays in the vtable");
        realize(cinfo);
    }
}

/// [`call`] on both kinds of object, which must agree.
#[allow(dead_code)] // the C-parity suite compares one kind at a time
pub fn call_both(precision: c_int, slot: Slot, pool_id: c_int, width: u32, rows: u32) -> Outcome {
    let decompress: Outcome = call(Kind::Decompress, precision, slot, pool_id, width, rows);
    let compress: Outcome = call(Kind::Compress, precision, slot, pool_id, width, rows);
    assert_eq!(
        decompress, compress,
        "{slot:?}({width}, {rows}) at {precision}-bit: a decompressor and a compressor disagree"
    );
    decompress
}

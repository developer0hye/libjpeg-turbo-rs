//! P4-333: `jpeg_alloc_quant_table` and `jpeg_alloc_huff_table` take their
//! table from the object's memory manager, at every pointer width.
//!
//! Upstream allocates both tables with
//! `(*cinfo->mem->alloc_small) (cinfo, JPOOL_PERMANENT, sizeof(...))`
//! (`jcomapi.c:222-243`), so a table lives in the permanent pool and
//! `jpeg_destroy` frees it with the pool. The shim found `mem` at a literal
//! byte 8 of the `jpeg_common_fields` prefix. `mem` follows one pointer
//! (`jpeglib.h:318-324`), so that is right on a 64-bit target only. On a
//! 32-bit target byte 8 is `progress`, so the table did not come from the
//! object's memory manager: with no progress monitor installed it came from
//! the global heap, outside the pool.
//!
//! Each test replaces `mem->alloc_small` with a recorder that forwards to the
//! original, and checks that the table came from it, from the permanent pool,
//! with the size `jpeglib.h` gives the struct (pinned here, not taken from the
//! Rust mirror the allocator uses), and with `sent_table` FALSE. A 64-bit host
//! passes before and after the fix. On a 32-bit target without the fix every
//! test fails — measured under Miri for `armv7-unknown-linux-gnueabihf`, where
//! the four without a monitor fail their assertions and the monitor case stops
//! on a Miri error; run natively, that case may crash instead. `armv7.yml`
//! runs this suite under `qemu-arm` for that reason.
//!
//! The recorder fills each block it returns with a non-zero byte before the
//! shim sees it, so a table allocator that skipped its zero-fill would leave
//! `sent_table` non-zero and fail natively, on every leg, not only under Miri
//! (which would report the read of uninitialised memory). `jpeg_copy_critical_parameters` reaches the
//! same allocation for each quantization table it copies into an empty slot of
//! the destination (by reading; not exercised here).
//!
//! Everything the shim retains a pointer to is a `Box::into_raw` pointer,
//! released after the object is destroyed, so no Rust reference is live
//! across a call.

use std::cell::Cell;
use std::ffi::{c_int, c_long, c_void};

use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg_CreateCompress, jpeg_CreateDecompress, jpeg_alloc_huff_table, jpeg_alloc_quant_table,
    jpeg_destroy_compress, jpeg_destroy_decompress, jpeg_std_error, JHuffTblPublic,
    JQuantTblPublic, JpegCompressPublic, JpegDecompressPublic, JpegErrorMgr,
};
use libjpeg_turbo_rs_capi::memmgr::{AllocFn, JpegMemoryMgr, JPOOL_PERMANENT};

/// The version the create guard expects (P4-110).
const JPEG_LIB_VERSION: c_int = 80;
/// `sizeof(JQUANT_TBL)` from `jpeglib.h` as the headers this crate installs
/// define it: `UINT16 quantval[64]` (128 bytes) and `boolean sent_table`, an
/// `int` (`jmorecfg.h:203-205`). That holds on every target, Windows included:
/// the installed `jconfig.h` has no `_WIN32` block. Stock's does
/// (`jconfig.h.in:37-45`), making `boolean` an `unsigned char` there, so stock
/// Windows headers give 130 and 274 bytes (P4-334).
const JQUANT_TBL_SIZE: usize = 132;
/// `sizeof(JHUFF_TBL)`, same headers: `UINT8 bits[17]` and `UINT8 huffval[256]`
/// (273 bytes), padded to 276 for the `int` `sent_table`, then that flag.
const JHUFF_TBL_SIZE: usize = 280;
/// What the recorder fills each block with, so a missing zero-fill shows.
const FILL_BYTE: u8 = 0xA5;

/// `struct jpeg_progress_mgr` (`jpeglib.h`), for a caller-installed monitor.
#[repr(C)]
struct ProgressMgr {
    progress_monitor: Option<unsafe extern "C" fn(*mut c_void)>,
    pass_counter: c_long,
    pass_limit: c_long,
    completed_passes: c_int,
    total_passes: c_int,
}

/// One `alloc_small` call the recorder saw.
#[derive(Clone, Copy, Debug, PartialEq)]
struct AllocCall {
    pool_id: c_int,
    size: usize,
    returned: *mut c_void,
}

thread_local! {
    /// The `alloc_small` the recorder forwards to. Per thread because the
    /// harness runs these tests concurrently.
    static FORWARD_TO: Cell<Option<AllocFn>> = const { Cell::new(None) };
    /// The last call the recorder saw, and how many it saw.
    static LAST_CALL: Cell<Option<AllocCall>> = const { Cell::new(None) };
    static CALLS: Cell<usize> = const { Cell::new(0) };
    /// How many times the progress monitor ran.
    static MONITOR_CALLS: Cell<usize> = const { Cell::new(0) };
    /// The first `error_exit` code, if any.
    static RAISED: Cell<Option<c_int>> = const { Cell::new(None) };
}

unsafe extern "C" fn recording_alloc_small(
    cinfo: *mut c_void,
    pool_id: c_int,
    size: usize,
) -> *mut c_void {
    let forward: AllocFn = FORWARD_TO
        .with(Cell::get)
        .expect("the recorder is installed only after FORWARD_TO is set");
    // SAFETY: the original `alloc_small` of this object's memory manager,
    // called with the arguments the shim passed.
    let returned: *mut c_void = unsafe { forward(cinfo, pool_id, size) };
    if !returned.is_null() {
        // SAFETY: `alloc_small` returned a block of at least `size` bytes.
        // Filled so `sent_table` reads non-zero unless the shim clears it,
        // as upstream's `jpeg_alloc_*_table` does (`jcomapi.c:229`, `:241`).
        unsafe { std::ptr::write_bytes(returned.cast::<u8>(), FILL_BYTE, size) };
    }
    LAST_CALL.with(|last: &Cell<Option<AllocCall>>| {
        last.set(Some(AllocCall {
            pool_id,
            size,
            returned,
        }))
    });
    CALLS.with(|calls: &Cell<usize>| calls.set(calls.get() + 1));
    returned
}

unsafe extern "C" fn counting_monitor(_cinfo: *mut c_void) {
    MONITOR_CALLS.with(|calls: &Cell<usize>| calls.set(calls.get() + 1));
}

/// Records the code and returns, so an unexpected raise is an assertion
/// failure rather than an abort.
unsafe extern "C" fn recording_error_exit(cinfo: *mut c_void) {
    // SAFETY: `err` is the first field of either object.
    unsafe {
        let err: *mut JpegErrorMgr = (cinfo as *const *mut JpegErrorMgr).read();
        let code: c_int = std::ptr::addr_of!((*err).msg_code).read();
        RAISED.with(|raised: &Cell<Option<c_int>>| {
            if raised.get().is_none() {
                raised.set(Some(code));
            }
        });
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Compress,
    Decompress,
}

/// A created object, its error manager and an optional progress monitor,
/// each held as a `Box::into_raw` pointer.
struct Object {
    kind: Kind,
    cinfo: *mut c_void,
    err: *mut JpegErrorMgr,
    progress: *mut ProgressMgr,
}

impl Object {
    fn create(kind: Kind, with_monitor: bool) -> Object {
        for cell in [&CALLS, &MONITOR_CALLS] {
            cell.with(|calls: &Cell<usize>| calls.set(0));
        }
        LAST_CALL.with(|last: &Cell<Option<AllocCall>>| last.set(None));
        RAISED.with(|raised: &Cell<Option<c_int>>| raised.set(None));
        // SAFETY: plain `#[repr(C)]` data (pointers, integers, `Option<fn>`)
        // for which all-zero is valid.
        let err: *mut JpegErrorMgr =
            Box::into_raw(Box::new(unsafe { std::mem::zeroed::<JpegErrorMgr>() }));
        let cinfo: *mut c_void = match kind {
            // SAFETY: as above.
            Kind::Compress => Box::into_raw(Box::new(unsafe {
                std::mem::zeroed::<JpegCompressPublic>()
            })) as *mut c_void,
            // SAFETY: as above.
            Kind::Decompress => Box::into_raw(Box::new(unsafe {
                std::mem::zeroed::<JpegDecompressPublic>()
            })) as *mut c_void,
        };
        // SAFETY: `err` and `cinfo` are live, zeroed and sized for their
        // types; `err` is installed before the create call, as upstream
        // requires.
        unsafe {
            jpeg_std_error(err);
            (*err).error_exit = Some(recording_error_exit);
            (cinfo as *mut *mut JpegErrorMgr).write(err);
            match kind {
                Kind::Compress => jpeg_CreateCompress(
                    cinfo,
                    JPEG_LIB_VERSION,
                    std::mem::size_of::<JpegCompressPublic>(),
                ),
                Kind::Decompress => jpeg_CreateDecompress(
                    cinfo,
                    JPEG_LIB_VERSION,
                    std::mem::size_of::<JpegDecompressPublic>(),
                ),
            }
        }
        assert_eq!(RAISED.with(Cell::get), None, "create must not raise");

        let progress: *mut ProgressMgr = if with_monitor {
            Box::into_raw(Box::new(ProgressMgr {
                progress_monitor: Some(counting_monitor),
                pass_counter: 0,
                pass_limit: 0,
                completed_passes: 0,
                total_passes: 0,
            }))
        } else {
            std::ptr::null_mut()
        };
        let object: Object = Object {
            kind,
            cinfo,
            err,
            progress,
        };
        // SAFETY: the object was just created; `progress` is a field of
        // both mirrors, written through the raw pointer as a C caller does.
        unsafe {
            match kind {
                Kind::Compress => {
                    (*(cinfo as *mut JpegCompressPublic)).progress = progress as *mut c_void
                }
                Kind::Decompress => {
                    (*(cinfo as *mut JpegDecompressPublic)).progress = progress as *mut c_void
                }
            }
        }
        object.install_recorder();
        object
    }

    fn mem(&self) -> *mut JpegMemoryMgr {
        // SAFETY: the object is live; `mem` is a field of both mirrors.
        let mem: *mut c_void = unsafe {
            match self.kind {
                Kind::Compress => (*(self.cinfo as *mut JpegCompressPublic)).mem,
                Kind::Decompress => (*(self.cinfo as *mut JpegDecompressPublic)).mem,
            }
        };
        assert!(!mem.is_null(), "a created object has a memory manager");
        mem as *mut JpegMemoryMgr
    }

    /// Replace `mem->alloc_small` with the recorder, as a C caller may.
    fn install_recorder(&self) {
        let mem: *mut JpegMemoryMgr = self.mem();
        // SAFETY: `mem` is the object's live memory manager; its slots are
        // written through the raw pointer.
        unsafe {
            let original: AllocFn = (*mem).alloc_small.expect("alloc_small is installed");
            FORWARD_TO.with(|forward: &Cell<Option<AllocFn>>| forward.set(Some(original)));
            (*mem).alloc_small = Some(recording_alloc_small);
        }
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: each pointer came from `Box::into_raw` above and is freed
        // once, after the object that refers to it is destroyed.
        unsafe {
            match self.kind {
                Kind::Compress => {
                    jpeg_destroy_compress(self.cinfo);
                    drop(Box::from_raw(self.cinfo as *mut JpegCompressPublic));
                }
                Kind::Decompress => {
                    jpeg_destroy_decompress(self.cinfo);
                    drop(Box::from_raw(self.cinfo as *mut JpegDecompressPublic));
                }
            }
            drop(Box::from_raw(self.err));
            if !self.progress.is_null() {
                drop(Box::from_raw(self.progress));
            }
        }
    }
}

/// The table at `table` came from the recorder: one call, permanent pool,
/// `size` bytes, and that call's pointer.
fn assert_from_permanent_pool(table: *mut c_void, size: usize, what: &str) {
    assert!(!table.is_null(), "{what}: NULL table");
    assert_eq!(
        CALLS.with(Cell::get),
        1,
        "{what}: must allocate through mem->alloc_small exactly once"
    );
    assert_eq!(
        LAST_CALL.with(Cell::get),
        Some(AllocCall {
            pool_id: JPOOL_PERMANENT,
            size,
            returned: table,
        }),
        "{what}: must be the permanent-pool allocation"
    );
    assert_eq!(MONITOR_CALLS.with(Cell::get), 0, "{what}: monitor ran");
    assert_eq!(RAISED.with(Cell::get), None, "{what}: raised");
}

fn check_quant_table(kind: Kind, with_monitor: bool) {
    let object: Object = Object::create(kind, with_monitor);
    // SAFETY: `object.cinfo` is a created object.
    let table: *mut JQuantTblPublic = unsafe { jpeg_alloc_quant_table(object.cinfo) };
    assert_from_permanent_pool(
        table as *mut c_void,
        JQUANT_TBL_SIZE,
        "jpeg_alloc_quant_table",
    );
    // SAFETY: the table is live in the object's pool until the destroy.
    unsafe {
        assert_eq!((*table).sent_table, 0, "sent_table starts FALSE");
    }
}

fn check_huff_table(kind: Kind, with_monitor: bool) {
    let object: Object = Object::create(kind, with_monitor);
    // SAFETY: `object.cinfo` is a created object.
    let table: *mut JHuffTblPublic = unsafe { jpeg_alloc_huff_table(object.cinfo) };
    assert_from_permanent_pool(
        table as *mut c_void,
        JHUFF_TBL_SIZE,
        "jpeg_alloc_huff_table",
    );
    // SAFETY: as above.
    unsafe {
        assert_eq!((*table).sent_table, 0, "sent_table starts FALSE");
    }
}

#[test]
fn compressor_quant_table_comes_from_the_permanent_pool() {
    check_quant_table(Kind::Compress, false);
}

#[test]
fn decompressor_quant_table_comes_from_the_permanent_pool() {
    check_quant_table(Kind::Decompress, false);
}

#[test]
fn compressor_huff_table_comes_from_the_permanent_pool() {
    check_huff_table(Kind::Compress, false);
}

#[test]
fn decompressor_huff_table_comes_from_the_permanent_pool() {
    check_huff_table(Kind::Decompress, false);
}

/// A progress monitor on the object does not change where tables come from,
/// and allocating a table does not run it: both tables, on both kinds of
/// object.
#[test]
fn tables_ignore_an_installed_progress_monitor() {
    for kind in [Kind::Compress, Kind::Decompress] {
        check_quant_table(kind, true);
        check_huff_table(kind, true);
    }
}

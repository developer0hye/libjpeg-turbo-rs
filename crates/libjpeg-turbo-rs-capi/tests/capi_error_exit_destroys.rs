//! P4-302 (#735): an `error_exit` that destroys the object before it leaves.
//!
//! Upstream's default handler (`jerror.c` `error_exit`) prints the message,
//! calls `jpeg_destroy(cinfo)` and then `exit`s; a custom handler commonly
//! calls `jpeg_destroy_decompress` before its `longjmp`. Either way the
//! shim's private state is freed *while the shim's own frames are still on
//! the stack below the handler*. That is only sound if none of those frames
//! holds a reference into the freed memory as a function argument: Stacked
//! and Tree Borrows both protect a reference argument for the whole call,
//! and deallocating protected memory is undefined behaviour even when
//! nothing reads it afterwards.
//!
//! The shim's `raise_classic_error` / `raise_native_error` used to take the
//! private `last_error: &mut CString` as an argument and call `error_exit`
//! with it still protected; `dest_mgr_is_reusable`, `finish_dest_flush` and
//! the `run_*_and_flush` helpers raised with `&`/`&mut` arguments into the
//! compressor's private state or `cinfo`. Today the message is recorded by
//! `record_classic_error` / `record_native_error`, which return first, and
//! `ClassicRaise::raise` is called with `cinfo` alone from the `extern "C"`
//! frame. In four of the six cases native code shows nothing — no byte is
//! read after the free — so they matter under Miri, which reports the
//! destroy's access to the protected memory (Stacked and Tree Borrows
//! alike). The suspending-destination and coefficient-budget cases also
//! read the freed private state once the handler returned, and the old code
//! failed them natively too (on `31f53991`, aarch64 macOS: a SIGSEGV, and a
//! non-NULL array). All six run natively, where they pin the observable
//! half: one `error_exit` call with the expected code, the private state
//! released, and the entry point returning without touching the destroyed
//! object.
//!
//! The two 256 MiB buffering caps (`drain_caller_source_mgr`,
//! `finish_body_drain`) raise the same way but are not driven here: reaching
//! them means feeding a quarter gigabyte through an interpreter.
//!
//! A Rust handler cannot `longjmp` or `exit` here, so it returns after the
//! destroy, as upstream's would if `exit` were a no-op. The shim's contract
//! for a returning handler is that the raising entry point stops touching the
//! object; that is what lets the same test run unchanged under Miri.
//!
//! The decode cases fail before any sample is produced and two of the
//! compress cases before any encode. The flush case needs a real 1x1 encode,
//! and encodes lossless, which reaches no SIMD kernel (aarch64 Miri cannot
//! interpret the NEON DCT). All six interpret on x86_64 (the CI Miri job) and
//! on aarch64; no other Miri target has been tried. (A seventh, for P4-277,
//! raises where the native decode failure does.)

use std::ffi::{c_int, c_void};
use std::os::raw::c_ulong;
use std::sync::{Mutex, MutexGuard};

use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg_CreateCompress, jpeg_CreateDecompress, jpeg_destroy, jpeg_enable_lossless,
    jpeg_finish_compress, jpeg_mem_dest, jpeg_mem_src, jpeg_read_coefficients, jpeg_read_header,
    jpeg_set_defaults, jpeg_start_compress, jpeg_start_decompress, jpeg_std_error, jpeg_stdio_dest,
    jpeg_write_scanlines, live_compress_private_count_for_tests,
    live_decompress_private_count_for_tests, JpegCompressPublic, JpegDecompressPublic,
    JpegDestinationMgr, JpegErrorMgr,
};
use libjpeg_turbo_rs_capi::memmgr::JpegMemoryMgr;

extern "C" {
    /// `jpeg_mem_dest` may hand back a `malloc`ed buffer the caller frees.
    fn free(ptr: *mut c_void);
}

const JPEG_LIB_VERSION: c_int = 80;
const JPEG_SUSPENDED: c_int = 0;
const JPEG_HEADER_OK: c_int = 1;
const JCS_GRAYSCALE: c_int = 1;
const JCS_RGB: c_int = 2;

/// `jerror.h` codes and the state values upstream passes with them.
/// What the shim's native-error translator reports for `CorruptData`; only
/// `record_native_error` produces it from an 8-bit `jpeg_start_decompress`.
const JERR_BAD_DCT_COEF: c_int = 6;
const JERR_BAD_STATE: c_int = 21;
const JERR_BUFFER_SIZE: c_int = 24;
const JERR_CANT_SUSPEND: c_int = 25;
/// `jerror.h:114` — "Memory limit exceeded", raised by the shim's own
/// `realize_virt_arrays` when the virtual arrays exceed `max_memory_to_use`.
const JERR_NO_BACKING_STORE: c_int = 51;
const DSTATE_READY: c_int = 202;
const CSTATE_START: c_int = 100;

/// A 1x1 4:2:2 baseline stream from stock `cjpeg`; its decode stays off the
/// SIMD kernels.
const ONE_BY_ONE: &[u8] = include_bytes!("../../../tests/fixtures/cjpeg_1x1_422.jpg");

/// A 1x100 4:2:2 baseline stream from stock `cjpeg`. Under a 1-byte
/// `max_memory_to_use`, stock libjpeg-turbo's `jpeg_read_coefficients` raises
/// `JERR_NO_BACKING_STORE` for it (measured against Homebrew's
/// `libjpeg.8.dylib`), while it accepts `ONE_BY_ONE`, whose rows all fit in
/// one access window. So the budget case does not lean on the shim's stricter
/// budget (P4-14).
const ONE_BY_HUNDRED: &[u8] = include_bytes!("../../../tests/fixtures/cjpeg_1x100_strip_422.jpg");

/// Written into `msg_parm` just before a call whose error carries no
/// parameter: stock's `ERREXIT` leaves the slot alone, so the handler must see
/// this value, not a zero the shim wrote.
const PARM_SENTINEL: c_int = 0x5A5A;

/// Offset of the first component's table-selector byte in `ONE_BY_ONE`'s SOS
/// (`FF DA` at 609, then length, `Ns`, `Cs1`, then `Td1:Ta1`).
const SOS_FIRST_SELECTOR: usize = 615;

/// The live-instance counters are process-wide and libtest runs this file's
/// tests on parallel threads, so every test holds this while it counts.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Error manager with a record of what `error_exit` saw. Recovered in the
/// handler by casting `cinfo->err`, the way a C consumer embeds
/// `struct jpeg_error_mgr` as the first member of its own struct.
#[repr(C)]
struct DestroyingErrorMgr {
    pub_mgr: JpegErrorMgr,
    calls: c_int,
    msg_code: c_int,
    first_parm: c_int,
}

impl DestroyingErrorMgr {
    fn boxed() -> Box<DestroyingErrorMgr> {
        let mut mgr: Box<DestroyingErrorMgr> = Box::new(DestroyingErrorMgr {
            pub_mgr: unsafe { std::mem::zeroed() },
            calls: 0,
            msg_code: 0,
            first_parm: 0,
        });
        // Derived from the whole box so the handler's writes to the trailing
        // fields stay inside the provenance the shim was given.
        let whole: *mut DestroyingErrorMgr = &mut *mgr;
        unsafe {
            jpeg_std_error(whole as *mut JpegErrorMgr);
            (*whole).pub_mgr.error_exit = Some(destroying_error_exit);
            (*whole).pub_mgr.output_message = Some(quiet_output_message);
        }
        mgr
    }
}

/// Upstream's `error_exit` without the `exit`: record the failure, then
/// `jpeg_destroy(cinfo)` — the call that frees the shim's private state while
/// the raising frames are still live below this one.
unsafe extern "C" fn destroying_error_exit(cinfo: *mut c_void) {
    unsafe {
        // `err` is the first field of both cinfo structs (`j_common_ptr`).
        let err: *mut DestroyingErrorMgr =
            (cinfo as *const *mut JpegErrorMgr).read() as *mut DestroyingErrorMgr;
        (*err).calls += 1;
        (*err).msg_code = (*err).pub_mgr.msg_code;
        let parm: *const u8 = std::ptr::addr_of!((*err).pub_mgr.msg_parm) as *const u8;
        (*err).first_parm = (parm as *const c_int).read_unaligned();
        jpeg_destroy(cinfo);
    }
}

unsafe extern "C" fn quiet_output_message(_cinfo: *mut c_void) {}

unsafe fn create_decompress(cinfo: *mut JpegDecompressPublic, err: *mut DestroyingErrorMgr) {
    unsafe {
        std::ptr::write_bytes(cinfo, 0, 1);
        (*cinfo).err = err as *mut JpegErrorMgr;
        jpeg_CreateDecompress(
            cinfo as *mut c_void,
            JPEG_LIB_VERSION,
            std::mem::size_of::<JpegDecompressPublic>(),
        );
        assert!(
            !(*cinfo).mem.is_null(),
            "jpeg_CreateDecompress refused the v8 mirror"
        );
    }
}

unsafe fn create_compress(cinfo: *mut JpegCompressPublic, err: *mut DestroyingErrorMgr) {
    unsafe {
        std::ptr::write_bytes(cinfo, 0, 1);
        (*cinfo).err = err as *mut JpegErrorMgr;
        jpeg_CreateCompress(
            cinfo as *mut c_void,
            JPEG_LIB_VERSION,
            std::mem::size_of::<JpegCompressPublic>(),
        );
        assert!(
            !(*cinfo).mem.is_null(),
            "jpeg_CreateCompress refused the v8 mirror"
        );
    }
}

/// Seed the first `msg_parm` slot with `PARM_SENTINEL` through
/// `cinfo->err`, the pointer the shim and the handler use. A fresh `&mut`
/// from the test's `Box` would retag the manager under Miri and invalidate it.
unsafe fn seed_parm_sentinel(cinfo: *mut c_void) {
    unsafe {
        let err: *mut JpegErrorMgr = (cinfo as *const *mut JpegErrorMgr).read();
        let parm: *mut u8 = std::ptr::addr_of_mut!((*err).msg_parm) as *mut u8;
        (parm as *mut c_int).write_unaligned(PARM_SENTINEL);
    }
}

/// What the handler recorded, read after the raising call has returned.
fn recorded(err: &DestroyingErrorMgr) -> (c_int, c_int, c_int) {
    (err.calls, err.msg_code, err.first_parm)
}

/// A `record_classic_error` site: a second `jpeg_read_header` from
/// `DSTATE_READY` is `JERR_BAD_STATE` with the state as the parameter
/// (`jdapimin.c:278-281`). The handler destroys the decompressor, freeing
/// the private state whose `last_error` the shim had just written.
#[test]
fn bad_state_raise_survives_an_error_exit_that_destroys_the_decompressor() {
    let _guard: MutexGuard<'static, ()> = serial();
    let live_before: usize = live_decompress_private_count_for_tests();
    let mut err: Box<DestroyingErrorMgr> = DestroyingErrorMgr::boxed();
    let mut cinfo: Box<JpegDecompressPublic> = Box::new(unsafe { std::mem::zeroed() });
    let cinfo_ptr: *mut JpegDecompressPublic = &mut *cinfo;
    let cv: *mut c_void = cinfo_ptr as *mut c_void;
    unsafe {
        create_decompress(cinfo_ptr, &mut *err);
        assert_eq!(live_decompress_private_count_for_tests(), live_before + 1);
        jpeg_mem_src(cv, ONE_BY_ONE.as_ptr(), ONE_BY_ONE.len() as c_ulong);
        assert_eq!(jpeg_read_header(cv, 1), JPEG_HEADER_OK);
        assert_eq!(recorded(&err), (0, 0, 0), "a valid header raised");

        assert_eq!(jpeg_read_header(cv, 1), JPEG_SUSPENDED);
        assert!(
            (*cinfo_ptr).mem.is_null(),
            "the handler's destroy did not run"
        );
    }
    assert_eq!(recorded(&err), (1, JERR_BAD_STATE, DSTATE_READY));
    assert_eq!(live_decompress_private_count_for_tests(), live_before);
}

/// The `record_native_error` site: `jpeg_start_decompress` on a stream whose
/// scan names Huffman table 2, which no DHT defines. The header is valid, so
/// `jpeg_read_header` accepts it, and the native decoder refuses the scan.
/// Stock refuses the same stream (`JERR_NO_HUFF_TABLE`, `jdhuff.c`); the shim
/// reports its translator's `CorruptData` code instead. Which code is right is
/// not this test's question: the code pins that the failure came through
/// `record_native_error`, and the count that it left through `error_exit` once.
#[test]
fn native_decode_raise_survives_an_error_exit_that_destroys_the_decompressor() {
    let mut stream: Vec<u8> = ONE_BY_ONE.to_vec();
    assert_eq!(
        &stream[SOS_FIRST_SELECTOR - 6..SOS_FIRST_SELECTOR + 1],
        &[0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00],
        "the fixture's SOS moved"
    );
    stream[SOS_FIRST_SELECTOR] = 0x22;
    start_decompress_raises_once(&stream);
}

/// The same for a DC table with the symbol 255, which stock refuses with
/// `JERR_BAD_HUFF_TABLE` (`jdhuff.c:248-260`, P4-277).
#[test]
fn a_dc_table_with_a_symbol_above_15_raises_from_start_decompress() {
    let mut stream: Vec<u8> = ONE_BY_ONE.to_vec();
    // DC table 0 anew: one code, of 16 bits
    let mut table: Vec<u8> = vec![0xFF, 0xC4, 0, 20, 0];
    table.extend([0; 15]);
    table.extend([1, 255]);
    let scan: usize = SOS_FIRST_SELECTOR - 6;
    stream.splice(scan..scan, table);
    start_decompress_raises_once(&stream);
}

/// The header of `stream` is accepted, and `jpeg_start_decompress` refuses it
/// through `error_exit`, once.
fn start_decompress_raises_once(stream: &[u8]) {
    let _guard: MutexGuard<'static, ()> = serial();
    let live_before: usize = live_decompress_private_count_for_tests();
    let mut err: Box<DestroyingErrorMgr> = DestroyingErrorMgr::boxed();
    let mut cinfo: Box<JpegDecompressPublic> = Box::new(unsafe { std::mem::zeroed() });
    let cinfo_ptr: *mut JpegDecompressPublic = &mut *cinfo;
    let cv: *mut c_void = cinfo_ptr as *mut c_void;
    unsafe {
        create_decompress(cinfo_ptr, &mut *err);
        jpeg_mem_src(cv, stream.as_ptr(), stream.len() as c_ulong);
        assert_eq!(jpeg_read_header(cv, 1), JPEG_HEADER_OK);
        assert_eq!(recorded(&err), (0, 0, 0), "the header raised");

        seed_parm_sentinel(cv);
        assert_eq!(jpeg_start_decompress(cv), 0);
        assert!(
            (*cinfo_ptr).mem.is_null(),
            "the handler's destroy did not run"
        );
    }
    let (calls, msg_code, parm): (c_int, c_int, c_int) = recorded(&err);
    assert_eq!(calls, 1, "one native failure, one error_exit");
    assert_eq!(
        msg_code, JERR_BAD_DCT_COEF,
        "not the native translator's code"
    );
    // Shim-specific: stock raises `JERR_NO_HUFF_TABLE` with the table number
    // as its parameter here (`jdhuff.c`), but the shim's translation is the
    // parameterless `JERR_BAD_DCT_COEF`, so the slot must stay as seeded.
    assert_eq!(
        parm, PARM_SENTINEL,
        "the shim's parameterless native translation wrote msg_parm"
    );
    assert_eq!(live_decompress_private_count_for_tests(), live_before);
}

/// A compress-side `record_classic_error` site: `jpeg_finish_compress` with no
/// `jpeg_start_compress` is `JERR_BAD_STATE` with `CSTATE_START`
/// (`jcapimin.c:184-190`). The handler frees the compressor's private state.
#[test]
fn finish_without_start_raise_survives_an_error_exit_that_destroys_the_compressor() {
    let _guard: MutexGuard<'static, ()> = serial();
    let live_before: usize = live_compress_private_count_for_tests();
    let mut err: Box<DestroyingErrorMgr> = DestroyingErrorMgr::boxed();
    let mut cinfo: Box<JpegCompressPublic> = Box::new(unsafe { std::mem::zeroed() });
    let cinfo_ptr: *mut JpegCompressPublic = &mut *cinfo;
    let cv: *mut c_void = cinfo_ptr as *mut c_void;
    unsafe {
        create_compress(cinfo_ptr, &mut *err);
        assert_eq!(live_compress_private_count_for_tests(), live_before + 1);
        (*cinfo_ptr).image_width = 1;
        (*cinfo_ptr).image_height = 1;
        (*cinfo_ptr).input_components = 3;
        (*cinfo_ptr).in_color_space = JCS_RGB;
        jpeg_set_defaults(cv);
        assert_eq!(recorded(&err), (0, 0, 0), "setup raised");

        jpeg_finish_compress(cv);
        assert!(
            (*cinfo_ptr).mem.is_null(),
            "the handler's destroy did not run"
        );
    }
    assert_eq!(recorded(&err), (1, JERR_BAD_STATE, CSTATE_START));
    assert_eq!(live_compress_private_count_for_tests(), live_before);
}

/// `dest_mgr_is_reusable`: `jpeg_stdio_dest` over the shim's own
/// `jpeg_mem_dest` manager is `JERR_BUFFER_SIZE`, as upstream's
/// `init_destination` identity check raises it (`jdatadst.c`). The refusal
/// used to run with shared references into the compressor's private state
/// as arguments. The `FILE *` is never touched on this path, so a dangling
/// non-null placeholder stands in for one.
#[test]
fn destination_refusal_survives_an_error_exit_that_destroys_the_compressor() {
    let _guard: MutexGuard<'static, ()> = serial();
    let live_before: usize = live_compress_private_count_for_tests();
    let mut err: Box<DestroyingErrorMgr> = DestroyingErrorMgr::boxed();
    let mut cinfo: Box<JpegCompressPublic> = Box::new(unsafe { std::mem::zeroed() });
    let cinfo_ptr: *mut JpegCompressPublic = &mut *cinfo;
    let cv: *mut c_void = cinfo_ptr as *mut c_void;
    let mut out_buffer: *mut u8 = std::ptr::null_mut();
    let mut out_size: c_ulong = 0;
    unsafe {
        create_compress(cinfo_ptr, &mut *err);
        jpeg_mem_dest(cv, &mut out_buffer, &mut out_size);
        assert_eq!(recorded(&err), (0, 0, 0), "jpeg_mem_dest raised");

        let placeholder_file: *mut c_void = std::ptr::NonNull::<u64>::dangling().as_ptr().cast();
        seed_parm_sentinel(cv);
        jpeg_stdio_dest(cv, placeholder_file);
        assert!(
            (*cinfo_ptr).mem.is_null(),
            "the handler's destroy did not run"
        );
        if !out_buffer.is_null() {
            free(out_buffer.cast());
        }
    }
    // Stock's `ERREXIT` (`jdatadst.c`) carries no parameter.
    assert_eq!(recorded(&err), (1, JERR_BUFFER_SIZE, PARM_SENTINEL));
    assert_eq!(live_compress_private_count_for_tests(), live_before);
}

/// An application destination manager with a 16-byte buffer whose
/// `empty_output_buffer` asks for suspension, which the deferred-encode shim
/// cannot honour.
#[repr(C)]
struct SuspendingDestination {
    pub_mgr: JpegDestinationMgr,
    buffer: [u8; 16],
}

unsafe extern "C" fn suspending_init_destination(cinfo: *mut c_void) {
    unsafe {
        let dest: *mut SuspendingDestination =
            (*(cinfo as *mut JpegCompressPublic)).dest as *mut SuspendingDestination;
        (*dest).pub_mgr.next_output_byte = std::ptr::addr_of_mut!((*dest).buffer).cast::<u8>();
        (*dest).pub_mgr.free_in_buffer = 16;
    }
}

unsafe extern "C" fn suspending_empty_output_buffer(_cinfo: *mut c_void) -> c_int {
    0
}

unsafe extern "C" fn quiet_term_destination(_cinfo: *mut c_void) {}

/// The flush path: a destination that suspends is `JERR_CANT_SUSPEND` from
/// `jpeg_finish_compress`. The failure is detected below the entry point, in
/// the helper that encodes and flushes, which used to raise it with `&mut`
/// arguments into the compressor's private state. A 1x1 grayscale lossless
/// encode writes more than 16 bytes, so the first refill already suspends.
#[test]
fn suspending_destination_raise_survives_an_error_exit_that_destroys_the_compressor() {
    let _guard: MutexGuard<'static, ()> = serial();
    let live_before: usize = live_compress_private_count_for_tests();
    let mut err: Box<DestroyingErrorMgr> = DestroyingErrorMgr::boxed();
    let mut cinfo: Box<JpegCompressPublic> = Box::new(unsafe { std::mem::zeroed() });
    let cinfo_ptr: *mut JpegCompressPublic = &mut *cinfo;
    let cv: *mut c_void = cinfo_ptr as *mut c_void;
    let mut dest: Box<SuspendingDestination> = Box::new(SuspendingDestination {
        pub_mgr: JpegDestinationMgr {
            next_output_byte: std::ptr::null_mut(),
            free_in_buffer: 0,
            init_destination: Some(suspending_init_destination),
            empty_output_buffer: Some(suspending_empty_output_buffer),
            term_destination: Some(quiet_term_destination),
        },
        buffer: [0u8; 16],
    });
    let mut row: [u8; 1] = [0x80];
    unsafe {
        create_compress(cinfo_ptr, &mut *err);
        (*cinfo_ptr).image_width = 1;
        (*cinfo_ptr).image_height = 1;
        (*cinfo_ptr).input_components = 1;
        (*cinfo_ptr).in_color_space = JCS_GRAYSCALE;
        jpeg_set_defaults(cv);
        // Lossless (predictor 1, no point transform): no DCT, so no SIMD
        // kernel, and the case interprets on every Miri target.
        jpeg_enable_lossless(cv, 1, 0);
        (*cinfo_ptr).dest = (&mut *dest as *mut SuspendingDestination).cast::<JpegDestinationMgr>();
        jpeg_start_compress(cv, 1);
        let mut row_ptr: *mut u8 = row.as_mut_ptr();
        assert_eq!(jpeg_write_scanlines(cv, &mut row_ptr, 1), 1);
        assert_eq!(
            recorded(&err),
            (0, 0, 0),
            "the encode raised before the flush"
        );

        seed_parm_sentinel(cv);
        jpeg_finish_compress(cv);
        assert!(
            (*cinfo_ptr).mem.is_null(),
            "the handler's destroy did not run"
        );
    }
    assert_eq!(recorded(&err), (1, JERR_CANT_SUSPEND, PARM_SENTINEL));
    assert_eq!(live_compress_private_count_for_tests(), live_before);
}

/// The shim's memory manager raises too: `jpeg_read_coefficients` realizes
/// the coefficient arrays through `cinfo->mem->realize_virt_arrays`, which
/// refuses a working set above `max_memory_to_use` with
/// `JERR_NO_BACKING_STORE` (`jmemmgr.c` `realize_virt_arrays`, P4-14). The
/// entry point used to keep borrows of its private state — the parsed
/// coefficients among them — across that call and read them afterwards, so a
/// handler that destroyed the decompressor and returned left the copy loop
/// reading freed memory. A 1-byte budget refuses the 1x100 frame's arrays,
/// in stock as in the shim.
#[test]
fn coefficient_budget_raise_survives_an_error_exit_that_destroys_the_decompressor() {
    let _guard: MutexGuard<'static, ()> = serial();
    let live_before: usize = live_decompress_private_count_for_tests();
    let mut err: Box<DestroyingErrorMgr> = DestroyingErrorMgr::boxed();
    let mut cinfo: Box<JpegDecompressPublic> = Box::new(unsafe { std::mem::zeroed() });
    let cinfo_ptr: *mut JpegDecompressPublic = &mut *cinfo;
    let cv: *mut c_void = cinfo_ptr as *mut c_void;
    unsafe {
        create_decompress(cinfo_ptr, &mut *err);
        jpeg_mem_src(cv, ONE_BY_HUNDRED.as_ptr(), ONE_BY_HUNDRED.len() as c_ulong);
        assert_eq!(jpeg_read_header(cv, 1), JPEG_HEADER_OK);
        assert_eq!(recorded(&err), (0, 0, 0), "the header raised");
        // Stock requests each component's array with an access window of
        // `v_samp_factor` rows, five times that for a progressive frame
        // (`jdcoefct.c:897-909`), and, short of budget, keeps one window per
        // array in memory; an array taller than its window needs backing
        // store, which `jmemnobs.c` refuses (`jmemmgr.c:793-800`). So stock
        // refuses this frame only if some array is taller than its window;
        // the 1x1 frame's are not.
        let components: usize = (*cinfo_ptr).num_components as usize;
        let window_factor: u32 = if (*cinfo_ptr).progressive_mode != 0 {
            5
        } else {
            1
        };
        let taller_than_window: bool = (0..components).any(|ci: usize| {
            let comp = (*cinfo_ptr).comp_info.add(ci);
            let v_samp: u32 = (*comp).v_samp_factor.max(1) as u32;
            let rows_in_array: u32 = (*comp).height_in_blocks.div_ceil(v_samp) * v_samp;
            rows_in_array > v_samp * window_factor
        });
        assert!(
            taller_than_window,
            "stock would fit this frame's arrays in a 1-byte budget"
        );
        (*((*cinfo_ptr).mem as *mut JpegMemoryMgr)).max_memory_to_use = 1;

        seed_parm_sentinel(cv);
        assert!(jpeg_read_coefficients(cv).is_null());
        assert!(
            (*cinfo_ptr).mem.is_null(),
            "the handler's destroy did not run"
        );
    }
    assert_eq!(recorded(&err), (1, JERR_NO_BACKING_STORE, PARM_SENTINEL));
    assert_eq!(live_decompress_private_count_for_tests(), live_before);
}

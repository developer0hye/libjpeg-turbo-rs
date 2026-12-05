//! P4-196 (#616): the generic `jpeg_abort` / `jpeg_destroy` must tear an
//! object down as the kind it is, at every pointer width.
//!
//! Both take a `j_common_ptr`, and in the shim both branch on
//! `cinfo->is_decompressor`, as upstream's `jpeg_abort` does
//! (`jcomapi.c:52-61`). Upstream's `jpeg_destroy` branches on it only under
//! `WITH_PROFILE`; otherwise it calls `self_destruct` and clears `mem` and
//! `global_state` (`jcomapi.c:210-213`). The flag follows four pointers in
//! `jpeg_common_fields` (`jpeglib.h:318-324`), so it sits at byte 32 on a
//! 64-bit target and at byte 16 on a 32-bit one. The shim read it at a literal
//! 32. On a 32-bit target that byte is `image_height` in both mirrors, so the
//! branch followed the image height instead of the object's kind:
//!
//! * a compressor whose `image_height` is set (any compressor a caller has
//!   configured) went through the *decompressor* abort and destroy;
//! * a decompressor that has not parsed a frame header yet (`image_height` is
//!   still 0) went through the *compressor* ones.
//!
//! Each entry point below has a test on each of those two objects. The
//! companions — a compressor that was never configured, a decompressor whose
//! header was read — took the right branch by accident before the fix. They
//! are here so that a dispatch on anything but the flag fails one side or the
//! other.
//!
//! A 64-bit host passes every case before and after the fix, because 32 is
//! the right offset there. On a 32-bit target without the fix the four tests
//! on those objects fail and the companions pass — measured under Miri for
//! `armv7-unknown-linux-gnueabihf`, where each failed on its asserted state.
//! `armv7.yml` runs this suite under `qemu-arm` for that reason.
//!
//! Each object is allocated as a zeroed union of the two mirrors. A real
//! caller allocates exactly one `struct`; here a misdispatched teardown stays
//! inside the allocation, so it fails on the asserted state — or, run
//! natively, may crash the binary through the type confusion itself — but
//! never by reading past a smaller allocation into the heap. Everything the
//! shim retains a pointer to is held as a raw pointer from `Box::into_raw`, so
//! no Rust reference is ever live across a call.
//!
//! The two compressor `jpeg_abort` tests also hand their second image to stock
//! `djpeg` when one is found (under `LIBJPEG_TURBO_PREFIX` when that is set,
//! else `/opt/homebrew/bin` or `PATH`), and print SKIP for that one check when
//! none is.

use std::cell::Cell;
use std::ffi::{c_int, c_long, c_ulong, c_void};
use std::mem::ManuallyDrop;
use std::path::PathBuf;

use libjpeg_turbo_rs_capi::inner::{Encoder, PixelFormat};
use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg_CreateCompress, jpeg_CreateDecompress, jpeg_abort, jpeg_destroy, jpeg_finish_compress,
    jpeg_mem_dest, jpeg_mem_src, jpeg_read_header, jpeg_set_defaults, jpeg_start_compress,
    jpeg_std_error, jpeg_write_scanlines, JpegCompressPublic, JpegDecompressPublic, JpegErrorMgr,
    JpegSourceMgr,
};

#[path = "../../../tests/helpers/oracle_prefix.rs"]
mod oracle_prefix;

/// The version the create guard expects (P4-110).
const JPEG_LIB_VERSION: c_int = 80;
/// `jpegint.h` global states.
const CSTATE_START: c_int = 100;
const DSTATE_START: c_int = 200;
const DSTATE_INHEADER: c_int = 201;
const DSTATE_READY: c_int = 202;
/// `jpeglib.h` return codes of `jpeg_read_header`.
const JPEG_SUSPENDED: c_int = 0;
const JPEG_HEADER_OK: c_int = 1;
/// `jpeglib.h`: `JCS_RGB`.
const JCS_RGB: c_int = 2;

const WIDTH: usize = 64;
const HEIGHT: usize = 48;
/// Pixel patterns: the aborted image and the one compressed after the abort
/// differ, so rows left over from the first would show in the second.
const ABORTED_IMAGE: usize = 0;
const REUSED_IMAGE: usize = 117;

extern "C" {
    /// `jpeg_mem_dest` hands its buffer to the caller, who releases it with
    /// `free` (`jdatadst.c`).
    fn free(ptr: *mut c_void);
}

thread_local! {
    /// The `msg_code` of the first `error_exit` on this thread, if any. Per
    /// thread because the harness runs these tests concurrently.
    static RAISED: Cell<Option<c_int>> = const { Cell::new(None) };
}

/// Records the code and returns. A real handler would `longjmp`; nothing here
/// is expected to raise, and returning keeps an unexpected raise an assertion
/// failure rather than an abort.
unsafe extern "C" fn recording_error_exit(cinfo: *mut c_void) {
    // SAFETY: `err` is the first field of either object, and the shim calls
    // this only with the object the test handed it.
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

fn assert_nothing_raised(context: &str) {
    let raised: Option<c_int> = RAISED.with(Cell::get);
    assert_eq!(
        raised, None,
        "{context}: error_exit fired with code {raised:?}"
    );
}

#[repr(C)]
union CommonObject {
    compress: ManuallyDrop<JpegCompressPublic>,
    decompress: ManuallyDrop<JpegDecompressPublic>,
}

/// `jpeg_mem_dest`'s out-parameters, which the shim writes at finish.
#[repr(C)]
struct MemDest {
    buffer: *mut u8,
    size: c_ulong,
}

/// One object plus everything it points at. Each field is a `Box::into_raw`
/// pointer, released in `Drop`, so the addresses the shim retains stay valid
/// and no reference to them is ever formed while the shim holds one.
struct Object {
    err: *mut JpegErrorMgr,
    storage: *mut CommonObject,
    /// Compressor only.
    dest: *mut MemDest,
    /// Decompressor suspended in its header only; null otherwise.
    source: *mut SuspendingSource,
}

impl Object {
    fn zeroed() -> Object {
        RAISED.with(|raised: &Cell<Option<c_int>>| raised.set(None));
        Object {
            // SAFETY: both are plain `#[repr(C)]` data — pointers, integers and
            // `Option<fn>` — for which all-zero is a valid value.
            err: Box::into_raw(Box::new(unsafe { std::mem::zeroed::<JpegErrorMgr>() })),
            storage: Box::into_raw(Box::new(unsafe { std::mem::zeroed::<CommonObject>() })),
            dest: Box::into_raw(Box::new(MemDest {
                buffer: std::ptr::null_mut(),
                size: 0,
            })),
            source: std::ptr::null_mut(),
        }
    }

    fn ptr(&self) -> *mut c_void {
        self.storage as *mut c_void
    }

    /// Both mirrors start at the union's address (`#[repr(C)]`).
    fn compress(&self) -> *mut JpegCompressPublic {
        self.storage as *mut JpegCompressPublic
    }

    fn decompress(&self) -> *mut JpegDecompressPublic {
        self.storage as *mut JpegDecompressPublic
    }

    /// Installs `jpeg_std_error` with a recording `error_exit` in `err`.
    ///
    /// # Safety
    /// `self.err` is live.
    unsafe fn std_error(&self) -> *mut JpegErrorMgr {
        unsafe {
            let err: *mut JpegErrorMgr = jpeg_std_error(self.err);
            (*err).error_exit = Some(recording_error_exit);
            err
        }
    }

    /// `jpeg_create_compress`, with a recording error handler.
    fn new_compressor() -> Object {
        let object: Object = Object::zeroed();
        // SAFETY: every pointer is a live allocation owned by `object`, and the
        // declared size is the compress mirror's.
        unsafe {
            (*object.compress()).err = object.std_error();
            jpeg_CreateCompress(
                object.ptr(),
                JPEG_LIB_VERSION,
                std::mem::size_of::<JpegCompressPublic>(),
            );
        }
        assert_nothing_raised("jpeg_CreateCompress");
        object
    }

    /// Sets the frame (`WIDTH` x `HEIGHT` RGB) and the defaults for it.
    fn configure(&self) {
        let c: *mut JpegCompressPublic = self.compress();
        // SAFETY: a created compressor; plain field writes, then the defaults
        // call `libjpeg.txt` requires after `in_color_space`.
        unsafe {
            (*c).image_width = WIDTH as u32;
            (*c).image_height = HEIGHT as u32;
            (*c).input_components = 3;
            (*c).in_color_space = JCS_RGB;
            jpeg_set_defaults(self.ptr());
        }
        assert_nothing_raised("configuring the compressor");
    }

    /// A compressor part-way through an image: started, with half its rows
    /// written. `image_height` is set, as it is on every configured compressor.
    fn new_compressor_mid_image() -> Object {
        let object: Object = Object::new_compressor();
        object.configure();
        object.reset_destination();
        // SAFETY: a configured compressor with a destination.
        unsafe { jpeg_start_compress(object.ptr(), 1) };
        object.write_rows(HEIGHT / 2, ABORTED_IMAGE);
        assert_nothing_raised("starting the compressor");
        // SAFETY: a created compressor.
        assert_eq!(
            unsafe { (*object.compress()).next_scanline },
            (HEIGHT / 2) as u32
        );
        object
    }

    /// Compresses one whole image with pixel pattern `pattern` into a fresh
    /// memory destination and returns the bytes.
    fn compress_image(&self, pattern: usize) -> Vec<u8> {
        self.reset_destination();
        // SAFETY: a configured compressor with a destination.
        unsafe { jpeg_start_compress(self.ptr(), 1) };
        // `jcapistd.c:62` — the start, not an abort, rewinds the row counter.
        // SAFETY: as above.
        assert_eq!(unsafe { (*self.compress()).next_scanline }, 0);
        self.write_rows(HEIGHT, pattern);
        // SAFETY: every row written.
        unsafe { jpeg_finish_compress(self.ptr()) };
        assert_nothing_raised("compressing an image");
        self.output()
    }

    fn write_rows(&self, count: usize, pattern: usize) {
        let mut row: Vec<u8> = vec![0; WIDTH * 3];
        for _ in 0..count {
            // SAFETY: a created compressor.
            let y: usize = unsafe { (*self.compress()).next_scanline } as usize;
            for (x, sample) in row.iter_mut().enumerate() {
                *sample = ((x * 5 + y * 3 + pattern) % 251) as u8;
            }
            let mut rows: [*mut u8; 1] = [row.as_mut_ptr()];
            // SAFETY: one row of `WIDTH * 3` samples, as configured.
            let written: u32 = unsafe { jpeg_write_scanlines(self.ptr(), rows.as_mut_ptr(), 1) };
            assert_eq!(written, 1, "jpeg_write_scanlines refused row {y}");
        }
    }

    /// `jpeg_create_decompress`, with a recording error handler.
    fn new_decompressor() -> Object {
        let object: Object = Object::zeroed();
        // SAFETY: as in `new_compressor`, with the decompress mirror's size.
        unsafe {
            (*object.decompress()).err = object.std_error();
            jpeg_CreateDecompress(
                object.ptr(),
                JPEG_LIB_VERSION,
                std::mem::size_of::<JpegDecompressPublic>(),
            );
        }
        assert_nothing_raised("jpeg_CreateDecompress");
        object
    }

    /// A decompressor whose source has delivered only the SOI marker and then
    /// suspended — a network reader waiting for more bytes. It is inside the
    /// header with no frame parsed, so `image_height` is still 0.
    fn new_decompressor_suspended_in_header() -> Object {
        let mut object: Object = Object::new_decompressor();
        object.source = SuspendingSource::soi_only(fixture_jpeg());
        let d: *mut JpegDecompressPublic = object.decompress();
        // SAFETY: the source lives until `object` drops, after every call that
        // can read it.
        let rc: c_int = unsafe {
            (*d).src = &raw mut (*object.source).pub_mgr;
            jpeg_read_header(object.ptr(), 1)
        };
        assert_nothing_raised("the suspended jpeg_read_header");
        assert_eq!(rc, JPEG_SUSPENDED, "the source serves only the SOI marker");
        // SAFETY: a created decompressor.
        unsafe {
            assert_eq!((*d).global_state, DSTATE_INHEADER);
            assert_eq!((*d).image_height, 0, "no frame header has been parsed");
        }
        object
    }

    /// A decompressor that has read a complete header from `jpeg`, which must
    /// outlive it.
    fn new_decompressor_after_header(jpeg: &[u8]) -> Object {
        let object: Object = Object::new_decompressor();
        let d: *mut JpegDecompressPublic = object.decompress();
        // SAFETY: `jpeg` outlives the object.
        let rc: c_int = unsafe {
            jpeg_mem_src(object.ptr(), jpeg.as_ptr(), jpeg.len() as c_ulong);
            jpeg_read_header(object.ptr(), 1)
        };
        assert_nothing_raised("jpeg_read_header");
        assert_eq!(rc, JPEG_HEADER_OK);
        // SAFETY: a created decompressor.
        unsafe {
            assert_eq!((*d).global_state, DSTATE_READY);
            assert_eq!((*d).image_height, HEIGHT as u32);
        }
        object
    }

    /// Installs the memory destination on a fresh buffer, releasing the old
    /// one first, as a caller does after an abort.
    ///
    /// Freeing `*outbuffer` is right only while the output has not outgrown
    /// the first buffer: once `empty_output_buffer` grows it, `jdatadst.c`
    /// frees the old buffer itself and publishes the new one only at
    /// `term_destination`. The aborted image here is half of a 64x48 frame,
    /// far short of the 4096-byte first buffer; keep it that way.
    fn reset_destination(&self) {
        // SAFETY: `dest` is live; its buffer, if any, came from `jpeg_mem_dest`.
        unsafe {
            if !(*self.dest).buffer.is_null() {
                free((*self.dest).buffer as *mut c_void);
            }
            (*self.dest).buffer = std::ptr::null_mut();
            (*self.dest).size = 0;
            jpeg_mem_dest(
                self.ptr(),
                &raw mut (*self.dest).buffer,
                &raw mut (*self.dest).size,
            );
        }
    }

    /// The bytes `jpeg_mem_dest` published.
    fn output(&self) -> Vec<u8> {
        // SAFETY: after `jpeg_finish_compress`, `size` bytes are at `buffer`.
        unsafe {
            std::slice::from_raw_parts((*self.dest).buffer, (*self.dest).size as usize).to_vec()
        }
    }
}

impl Drop for Object {
    fn drop(&mut self) {
        // SAFETY: each pointer came from `Box::into_raw` (or `jpeg_mem_dest`,
        // for the buffer) and is released exactly once, here. Every test has
        // destroyed the object by now, so the shim no longer holds them.
        unsafe {
            if !(*self.dest).buffer.is_null() {
                free((*self.dest).buffer as *mut c_void);
            }
            drop(Box::from_raw(self.dest));
            drop(Box::from_raw(self.storage));
            drop(Box::from_raw(self.err));
            if !self.source.is_null() {
                drop(Box::from_raw(self.source));
            }
        }
    }
}

/// A suspending source over `data[..limit]`: it serves what it is allowed to
/// in one piece, then suspends. `init_source` rewinds it, as libjpeg calls
/// that at the start of every image. `pub_mgr` comes first so the
/// `JpegSourceMgr *` stored in `cinfo->src` is this struct's address, as in
/// every libjpeg source manager.
#[repr(C)]
struct SuspendingSource {
    pub_mgr: JpegSourceMgr,
    data: Vec<u8>,
    offset: usize,
    limit: usize,
}

impl SuspendingSource {
    /// A source that has, so far, received only the SOI marker of `data`.
    fn soi_only(data: Vec<u8>) -> *mut SuspendingSource {
        assert_eq!(&data[..2], &[0xFF, 0xD8], "fixture must start with SOI");
        let mut source: Box<SuspendingSource> = Box::new(SuspendingSource {
            // SAFETY: plain `#[repr(C)]` data; all-zero is null / `None`.
            pub_mgr: unsafe { std::mem::zeroed() },
            data,
            offset: 0,
            limit: 2,
        });
        source.pub_mgr.init_source = Some(rewind_source);
        source.pub_mgr.fill_input_buffer = Some(serve_or_suspend);
        source.pub_mgr.skip_input_data = Some(skip_nothing);
        source.pub_mgr.term_source = Some(noop_source);
        Box::into_raw(source)
    }
}

/// The source manager a callback was handed.
///
/// # Safety
/// `cinfo` is a decompressor whose `src` is a live `SuspendingSource`.
unsafe fn source_of(cinfo: *mut c_void) -> *mut SuspendingSource {
    unsafe { (*(cinfo as *mut JpegDecompressPublic)).src as *mut SuspendingSource }
}

unsafe extern "C" fn rewind_source(cinfo: *mut c_void) {
    // SAFETY: only installed on a decompressor whose `src` is a live
    // `SuspendingSource`.
    unsafe {
        let src: *mut SuspendingSource = source_of(cinfo);
        (*src).offset = 0;
        (*src).pub_mgr.next_input_byte = std::ptr::null();
        (*src).pub_mgr.bytes_in_buffer = 0;
    }
}

unsafe extern "C" fn noop_source(_cinfo: *mut c_void) {}

unsafe extern "C" fn skip_nothing(_cinfo: *mut c_void, _num_bytes: c_long) {}

/// Serves everything up to `limit` at once, then suspends: returns FALSE
/// without touching the buffer, per `jpeglib.h`'s suspending-source contract.
unsafe extern "C" fn serve_or_suspend(cinfo: *mut c_void) -> c_int {
    // SAFETY: as in `rewind_source`; `data` outlives the object.
    unsafe {
        let src: *mut SuspendingSource = source_of(cinfo);
        let (offset, limit): (usize, usize) = ((*src).offset, (*src).limit);
        if offset >= limit {
            return 0;
        }
        (*src).pub_mgr.next_input_byte = (*src).data.as_ptr().add(offset);
        (*src).pub_mgr.bytes_in_buffer = limit - offset;
        (*src).offset = limit;
    }
    1
}

fn fixture_jpeg() -> Vec<u8> {
    let pixels: Vec<u8> = (0..WIDTH * HEIGHT * 3).map(|i| (i % 253) as u8).collect();
    Encoder::new(&pixels, WIDTH, HEIGHT, PixelFormat::Rgb)
        .quality(85)
        .encode()
        .expect("encode fixture")
}

/// The comparison above is shim against shim, so it cannot see output both
/// encodes get wrong. Stock `djpeg` must decode the bytes to a full frame.
fn assert_stock_djpeg_decodes(jpeg: &[u8]) {
    assert!(
        jpeg.starts_with(&[0xFF, 0xD8]) && jpeg.ends_with(&[0xFF, 0xD9]),
        "the output must run from SOI to EOI"
    );
    if cfg!(miri) {
        eprintln!("SKIP: C oracle comparison (Miri cannot spawn djpeg)");
        return;
    }
    let oracle_is_provisioned: bool = std::env::var_os("LIBJPEG_TURBO_PREFIX").is_some();
    let Some(djpeg) = oracle_prefix::c_tool_path("djpeg") else {
        assert!(
            !oracle_is_provisioned,
            "LIBJPEG_TURBO_PREFIX is set but has no djpeg"
        );
        eprintln!("SKIP: C oracle `djpeg` not found");
        return;
    };
    let tmp: tempfile::TempDir = tempfile::tempdir().expect("tempdir");
    let input: PathBuf = tmp.path().join("reused.jpg");
    std::fs::write(&input, jpeg).expect("write the oracle input");
    let output: std::process::Output = std::process::Command::new(&djpeg)
        .args(["-rgb", "-pnm"])
        .arg(&input)
        .output()
        .expect("run djpeg");
    assert!(
        output.status.success() && output.stderr.is_empty(),
        "{} rejected or warned: {}",
        djpeg.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let header: Vec<u8> = format!("P6\n{WIDTH} {HEIGHT}\n255\n").into_bytes();
    assert!(
        output.stdout.starts_with(&header),
        "djpeg must emit a {WIDTH}x{HEIGHT} binary PPM"
    );
    assert_eq!(output.stdout.len(), header.len() + WIDTH * HEIGHT * 3);
}

/// `jpeg_destroy` released the object the way that kind's own destroy does:
/// the memory manager and the private state are gone and the state is reset.
fn assert_destroyed(mem: *mut c_void, master: *mut c_void, global_state: c_int, kind: &str) {
    assert!(mem.is_null(), "{kind}: jpeg_destroy left `mem` set");
    assert!(
        master.is_null(),
        "{kind}: jpeg_destroy left the private state behind `master`, so it ran \
         the other kind's destroy"
    );
    assert_eq!(global_state, 0, "{kind}: jpeg_destroy left the state set");
}

// ---------------------------------------------------------------------------
// jpeg_abort
// ---------------------------------------------------------------------------

/// What a compressor that was never aborted produces for `pattern`.
fn reference_image(pattern: usize) -> Vec<u8> {
    let object: Object = Object::new_compressor();
    object.configure();
    let jpeg: Vec<u8> = object.compress_image(pattern);
    // SAFETY: a created compressor, destroyed once.
    unsafe { jpeg_destroy(object.ptr()) };
    jpeg
}

/// `jcomapi.c:59-60`: a compressor returns to `CSTATE_START`. Misdispatched,
/// the decompressor abort set `DSTATE_START` (200) on it instead. Stock leaves
/// `next_scanline` alone here (`jpeg_start_compress` rewinds it), so only the
/// state is asserted.
#[test]
fn jpeg_abort_returns_a_compressor_mid_image_to_cstate_start() {
    let object: Object = Object::new_compressor_mid_image();
    // SAFETY: a created compressor.
    unsafe { jpeg_abort(object.ptr()) };
    assert_nothing_raised("jpeg_abort");
    // SAFETY: as above.
    assert_eq!(unsafe { (*object.compress()).global_state }, CSTATE_START);

    // It then compresses a different image exactly as a compressor that was
    // never aborted does, so no row of the aborted image survives. (The
    // tables do, as `libjpeg.txt` says they persist for the object's
    // lifetime; both images use the same defaults.)
    let reused: Vec<u8> = object.compress_image(REUSED_IMAGE);
    assert_eq!(reused, reference_image(REUSED_IMAGE));
    assert_stock_djpeg_decodes(&reused);

    // SAFETY: a created compressor, destroyed once.
    unsafe { jpeg_destroy(object.ptr()) };
}

/// Companion: a compressor that was never configured (`image_height` 0).
#[test]
fn jpeg_abort_leaves_an_unconfigured_compressor_in_cstate_start() {
    let object: Object = Object::new_compressor();
    // SAFETY: a created compressor.
    unsafe { jpeg_abort(object.ptr()) };
    assert_nothing_raised("jpeg_abort");
    // SAFETY: as above.
    assert_eq!(unsafe { (*object.compress()).global_state }, CSTATE_START);
    object.configure();
    let jpeg: Vec<u8> = object.compress_image(REUSED_IMAGE);
    assert_eq!(jpeg, reference_image(REUSED_IMAGE));
    assert_stock_djpeg_decodes(&jpeg);
    // SAFETY: a created compressor, destroyed once.
    unsafe { jpeg_destroy(object.ptr()) };
}

/// `jcomapi.c:52-53`: a decompressor returns to `DSTATE_START`. One suspended
/// before any frame header was misdispatched to the compressor abort, which
/// set `CSTATE_START` (100), and the next `jpeg_read_header` refused the state.
#[test]
fn jpeg_abort_returns_a_decompressor_suspended_in_its_header_to_dstate_start() {
    let object: Object = Object::new_decompressor_suspended_in_header();
    let d: *mut JpegDecompressPublic = object.decompress();
    // SAFETY: a created decompressor.
    unsafe { jpeg_abort(object.ptr()) };
    assert_nothing_raised("jpeg_abort");
    // SAFETY: as above.
    assert_eq!(unsafe { (*d).global_state }, DSTATE_START);

    // Reusable: the rest of the stream arrives, and the next header read starts
    // the image again through `init_source`. (The caller's own source stays
    // installed; `jpeg_mem_src` would refuse to replace it with
    // `JERR_BUFFER_SIZE`, as `jdatasrc.c` does.)
    // SAFETY: the source is live until `object` drops.
    let rc: c_int = unsafe {
        (*object.source).limit = (*object.source).data.len();
        jpeg_read_header(object.ptr(), 1)
    };
    assert_nothing_raised("jpeg_read_header after jpeg_abort");
    assert_eq!(rc, JPEG_HEADER_OK);
    // SAFETY: as above.
    assert_eq!(unsafe { (*d).image_height }, HEIGHT as u32);

    // SAFETY: a created decompressor, destroyed once.
    unsafe { jpeg_destroy(object.ptr()) };
}

/// Companion: a decompressor with a parsed header (`image_height` set).
#[test]
fn jpeg_abort_returns_a_decompressor_after_its_header_to_dstate_start() {
    let jpeg: Vec<u8> = fixture_jpeg();
    let object: Object = Object::new_decompressor_after_header(&jpeg);
    // SAFETY: a created decompressor.
    unsafe { jpeg_abort(object.ptr()) };
    assert_nothing_raised("jpeg_abort");
    // SAFETY: as above.
    assert_eq!(unsafe { (*object.decompress()).global_state }, DSTATE_START);
    // SAFETY: a created decompressor, destroyed once.
    unsafe { jpeg_destroy(object.ptr()) };
}

// ---------------------------------------------------------------------------
// jpeg_destroy
// ---------------------------------------------------------------------------

#[test]
fn jpeg_destroy_releases_a_compressor_mid_image() {
    let object: Object = Object::new_compressor_mid_image();
    // SAFETY: a created compressor, destroyed once; then plain field reads.
    unsafe {
        jpeg_destroy(object.ptr());
        let c: *mut JpegCompressPublic = object.compress();
        assert_destroyed(
            (*c).mem,
            (*c).master,
            (*c).global_state,
            "compressor mid-image",
        );
    }
}

#[test]
fn jpeg_destroy_releases_a_decompressor_suspended_in_its_header() {
    let object: Object = Object::new_decompressor_suspended_in_header();
    // SAFETY: a created decompressor, destroyed once; then plain field reads.
    unsafe {
        jpeg_destroy(object.ptr());
        let d: *mut JpegDecompressPublic = object.decompress();
        assert_destroyed(
            (*d).mem,
            (*d).master,
            (*d).global_state,
            "headerless decompressor",
        );
    }
}

/// Companion: a compressor that was never configured (`image_height` 0).
#[test]
fn jpeg_destroy_releases_an_unconfigured_compressor() {
    let object: Object = Object::new_compressor();
    let c: *mut JpegCompressPublic = object.compress();
    // SAFETY: a created compressor, destroyed once; then plain field reads.
    unsafe {
        assert!(!(*c).master.is_null(), "create installs the private state");
        jpeg_destroy(object.ptr());
        assert_destroyed(
            (*c).mem,
            (*c).master,
            (*c).global_state,
            "unconfigured compressor",
        );
    }
}

/// Companion: a decompressor with a parsed header (`image_height` set).
#[test]
fn jpeg_destroy_releases_a_decompressor_after_its_header() {
    let jpeg: Vec<u8> = fixture_jpeg();
    let object: Object = Object::new_decompressor_after_header(&jpeg);
    let d: *mut JpegDecompressPublic = object.decompress();
    // SAFETY: a created decompressor, destroyed once; then plain field reads.
    unsafe {
        assert!(!(*d).master.is_null(), "create installs the private state");
        jpeg_destroy(object.ptr());
        assert_destroyed(
            (*d).mem,
            (*d).master,
            (*d).global_state,
            "decompressor after header",
        );
    }
}

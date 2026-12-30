//! P4-335: the `cinfo->src` / `cinfo->dest` pointer the library publishes
//! stays usable for as long as upstream's does. So do the pointers to virtual
//! arrays that its memory manager gives (P4-380).
//!
//! Upstream allocates the `jpeg_mem_src` / `jpeg_mem_dest` manager once, in
//! the permanent pool, and rewrites its fields in place on every later call
//! (`jdatasrc.c:258-289`, `jdatadst.c:251-291`). So a caller may read
//! `cinfo->src` / `cinfo->dest` at any point, and a copy taken before a second
//! `jpeg_mem_src` / `jpeg_mem_dest` names the same manager afterwards.
//!
//! `jpeg_stdio_src` / `jpeg_stdio_dest` do the same (`jdatasrc.c:213-249`,
//! `jdatadst.c:207-233`), and `jpeg_abort_compress` frees only the image pool,
//! so the manager and its cursor survive it.
//!
//! The shim keeps each manager in a heap block it owns. These tests read the
//! published pointer the way a C caller does: right after the install, after a
//! full encode or decode, and through a copy held across a second install or
//! an abort. The stdio tests open a real stream natively, as the setters'
//! contract requires; Miri cannot call `fopen`, so there they pass a
//! placeholder `FILE *` that is never dereferenced: neither install nor
//! destroy touches the file (only the fill and empty callbacks do, and these
//! tests run none).
//! Natively they check addresses and the values upstream's install leaves.
//! Under Miri they also check that the published pointer still has permission
//! to read the manager: a write the library makes to the manager through a
//! different path than that pointer would take that permission away, and Miri
//! reports the next read through the pointer.
//!
//! Everything runs lossless (no DCT), so no SIMD kernel is reached and every
//! test but the `djpeg` cross-check, which spawns a process, interprets on
//! every Miri target.

use std::cell::Cell;
use std::ffi::{c_int, c_void, CStr};
use std::os::raw::c_ulong;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg_CreateCompress, jpeg_CreateDecompress, jpeg_abort_compress, jpeg_destroy_compress,
    jpeg_destroy_decompress, jpeg_enable_lossless, jpeg_finish_compress, jpeg_finish_decompress,
    jpeg_mem_dest, jpeg_mem_src, jpeg_read_header, jpeg_read_scanlines, jpeg_set_defaults,
    jpeg_start_compress, jpeg_start_decompress, jpeg_std_error, jpeg_stdio_dest, jpeg_stdio_src,
    jpeg_write_scanlines, JpegCompressPublic, JpegDecompressPublic, JpegDestinationMgr,
    JpegErrorMgr, JpegSourceMgr,
};
use libjpeg_turbo_rs_capi::memmgr::{JpegMemoryMgr, JPOOL_IMAGE};

#[path = "../../../tests/helpers/oracle_prefix.rs"]
mod oracle_prefix;

extern "C" {
    /// `jpeg_mem_dest` may hand back a `malloc`ed buffer the caller frees.
    fn free(ptr: *mut c_void);
    fn fclose(file: *mut c_void) -> c_int;
}

/// `fopen` on the path's native bytes, so a valid non-UTF-8 temporary
/// directory still opens.
#[cfg(unix)]
fn open_c_stream(path: &Path, mode: &CStr) -> *mut c_void {
    use std::os::unix::ffi::OsStrExt;
    let c_path: std::ffi::CString =
        std::ffi::CString::new(path.as_os_str().as_bytes()).expect("no NUL in the temporary path");
    // SAFETY: both arguments are NUL-terminated strings that outlive the call.
    unsafe { narrow_fopen(c_path.as_ptr(), mode.as_ptr()) }
}

/// Elsewhere only a UTF-8 path can be spelled for narrow `fopen`.
#[cfg(not(any(unix, windows)))]
fn open_c_stream(path: &Path, mode: &CStr) -> *mut c_void {
    let c_path: std::ffi::CString =
        std::ffi::CString::new(path.to_str().expect("a UTF-8 temporary path"))
            .expect("no NUL in the temporary path");
    // SAFETY: both arguments are NUL-terminated strings that outlive the call.
    unsafe { narrow_fopen(c_path.as_ptr(), mode.as_ptr()) }
}

#[cfg(not(windows))]
extern "C" {
    #[link_name = "fopen"]
    fn narrow_fopen(path: *const std::ffi::c_char, mode: *const std::ffi::c_char) -> *mut c_void;
}

/// `_wfopen` on the path's UTF-16, since narrow `fopen` reads its argument in
/// the active code page and can miss a file under a non-ASCII profile.
#[cfg(windows)]
fn open_c_stream(path: &Path, mode: &CStr) -> *mut c_void {
    use std::os::windows::ffi::OsStrExt;
    extern "C" {
        fn _wfopen(path: *const u16, mode: *const u16) -> *mut c_void;
    }
    let wide_path: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
    let wide_mode: Vec<u16> = mode
        .to_bytes()
        .iter()
        .map(|byte: &u8| u16::from(*byte))
        .chain(Some(0))
        .collect();
    // SAFETY: both arguments are NUL-terminated UTF-16 strings that outlive
    // the call.
    unsafe { _wfopen(wide_path.as_ptr(), wide_mode.as_ptr()) }
}

/// The version the create guard expects (P4-110).
const JPEG_LIB_VERSION: c_int = 80;
const JCS_GRAYSCALE: c_int = 1;
const JPEG_HEADER_OK: c_int = 1;
/// `OUTPUT_BUF_SIZE` in `jdatadst.c`: the buffer `jpeg_mem_dest` allocates
/// when the caller passes none.
const MEM_DEST_INITIAL_SIZE: usize = 4096;

/// Big enough, with noise, that the lossless stream outgrows
/// `MEM_DEST_INITIAL_SIZE` and the destination's `empty_output_buffer` runs.
const WIDTH: usize = 96;
const HEIGHT: usize = 96;

thread_local! {
    /// The first `error_exit` code on this thread, if any.
    static RAISED: Cell<Option<c_int>> = const { Cell::new(None) };
}

/// Records the code and returns, so an unexpected raise fails an assertion
/// rather than exiting the test binary.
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

unsafe extern "C" fn quiet_output_message(_cinfo: *mut c_void) {}

fn take_raised() -> Option<c_int> {
    RAISED.with(|raised: &Cell<Option<c_int>>| raised.replace(None))
}

/// A compressor or decompressor with its error manager, in heap blocks the
/// shim may hold pointers into, destroyed on drop.
struct Object<T> {
    cinfo: NonNull<T>,
    err: NonNull<JpegErrorMgr>,
    destroy: unsafe extern "C" fn(*mut c_void),
}

impl<T> Object<T> {
    fn cv(&self) -> *mut c_void {
        self.cinfo.as_ptr().cast::<c_void>()
    }
}

impl<T> Drop for Object<T> {
    fn drop(&mut self) {
        // SAFETY: both blocks came from `Box::into_raw` in `new_*` and are
        // freed once, here, after the shim has released the object.
        unsafe {
            (self.destroy)(self.cv());
            drop(Box::from_raw(self.cinfo.as_ptr()));
            drop(Box::from_raw(self.err.as_ptr()));
        }
    }
}

fn new_error_mgr() -> NonNull<JpegErrorMgr> {
    // SAFETY: an all-zero `jpeg_error_mgr` is what C callers pass to
    // `jpeg_std_error`, which fills every field.
    let err: *mut JpegErrorMgr = Box::into_raw(Box::new(unsafe { std::mem::zeroed() }));
    // SAFETY: `err` is a live block this function owns.
    unsafe {
        jpeg_std_error(err);
        (*err).error_exit = Some(recording_error_exit);
        (*err).output_message = Some(quiet_output_message);
    }
    NonNull::new(err).expect("Box::into_raw is non-null")
}

fn new_compress() -> Object<JpegCompressPublic> {
    let err: NonNull<JpegErrorMgr> = new_error_mgr();
    // SAFETY: as for the error manager; `jpeg_CreateCompress` fills it.
    let cinfo: *mut JpegCompressPublic = Box::into_raw(Box::new(unsafe { std::mem::zeroed() }));
    // SAFETY: `cinfo` is a zeroed v8 compress struct with `err` set first.
    unsafe {
        (*cinfo).err = err.as_ptr();
        jpeg_CreateCompress(
            cinfo.cast::<c_void>(),
            JPEG_LIB_VERSION,
            std::mem::size_of::<JpegCompressPublic>(),
        );
        assert!(
            !(*cinfo).mem.is_null(),
            "jpeg_CreateCompress refused the v8 mirror"
        );
    }
    Object {
        cinfo: NonNull::new(cinfo).expect("Box::into_raw is non-null"),
        err,
        destroy: jpeg_destroy_compress,
    }
}

fn new_decompress() -> Object<JpegDecompressPublic> {
    let err: NonNull<JpegErrorMgr> = new_error_mgr();
    // SAFETY: as for `new_compress`.
    let cinfo: *mut JpegDecompressPublic = Box::into_raw(Box::new(unsafe { std::mem::zeroed() }));
    // SAFETY: `cinfo` is a zeroed v8 decompress struct with `err` set first.
    unsafe {
        (*cinfo).err = err.as_ptr();
        jpeg_CreateDecompress(
            cinfo.cast::<c_void>(),
            JPEG_LIB_VERSION,
            std::mem::size_of::<JpegDecompressPublic>(),
        );
        assert!(
            !(*cinfo).mem.is_null(),
            "jpeg_CreateDecompress refused the v8 mirror"
        );
    }
    Object {
        cinfo: NonNull::new(cinfo).expect("Box::into_raw is non-null"),
        err,
        destroy: jpeg_destroy_decompress,
    }
}

/// Deterministic noise, so the lossless stream does not compress well.
fn noise_image() -> Vec<u8> {
    let mut state: u32 = 0x1234_5678;
    (0..WIDTH * HEIGHT)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect()
}

/// Compress `pixels` (grayscale, `WIDTH` x `HEIGHT`) losslessly into a buffer
/// `jpeg_mem_dest` allocates, checking `cinfo->dest` through the pointer the
/// install published, before and after the encode. Returns the stream.
fn compress_to_memory(pixels: &[u8]) -> Vec<u8> {
    let object: Object<JpegCompressPublic> = new_compress();
    let cinfo: *mut JpegCompressPublic = object.cinfo.as_ptr();
    let mut out_buffer_slot: *mut u8 = std::ptr::null_mut();
    let mut out_size_slot: c_ulong = 0;
    // The shim keeps these two pointers and writes through them in later
    // calls, as it keeps a C caller's `&outbuffer` / `&outsize`. The test
    // reads the slots only through the same pointers: reading them by name
    // would be an access the kept pointers do not know about, which Tree
    // Borrows reports at the shim's next write (a local run; CI interprets
    // with Stacked Borrows, which does not).
    let out_buffer: *mut *mut u8 = std::ptr::addr_of_mut!(out_buffer_slot);
    let out_size: *mut c_ulong = std::ptr::addr_of_mut!(out_size_slot);
    // SAFETY: `object` is a live compressor; `out_buffer` / `out_size` outlive
    // it (it is dropped before they are read below for the last time).
    let stream: Vec<u8> = unsafe {
        jpeg_mem_dest(object.cv(), out_buffer, out_size);
        assert_eq!(take_raised(), None, "jpeg_mem_dest raised");
        let dest: *mut JpegDestinationMgr = (*cinfo).dest;
        assert!(!dest.is_null(), "jpeg_mem_dest installed no manager");
        // Upstream publishes the cursor from `jpeg_mem_dest` itself
        // (`jdatadst.c:289-290`), over the buffer it just allocated.
        assert!(!(*out_buffer).is_null(), "no initial buffer published");
        assert_eq!(*out_size as usize, MEM_DEST_INITIAL_SIZE);
        assert_eq!((*dest).next_output_byte, *out_buffer);
        assert_eq!((*dest).free_in_buffer, MEM_DEST_INITIAL_SIZE);

        (*cinfo).image_width = WIDTH as u32;
        (*cinfo).image_height = HEIGHT as u32;
        (*cinfo).input_components = 1;
        (*cinfo).in_color_space = JCS_GRAYSCALE;
        jpeg_set_defaults(object.cv());
        jpeg_enable_lossless(object.cv(), 1, 0);
        jpeg_start_compress(object.cv(), 1);
        assert_eq!(take_raised(), None, "jpeg_start_compress raised");
        for row in pixels.chunks_exact(WIDTH) {
            let mut row_ptr: *mut u8 = row.as_ptr().cast_mut();
            assert_eq!(jpeg_write_scanlines(object.cv(), &mut row_ptr, 1), 1);
        }
        jpeg_finish_compress(object.cv());
        assert_eq!(take_raised(), None, "the encode raised");

        assert_eq!((*cinfo).dest, dest, "the manager moved");
        assert!(
            *out_size as usize > MEM_DEST_INITIAL_SIZE,
            "the stream ({} bytes) did not outgrow the first buffer, so \
             empty_output_buffer never ran",
            *out_size
        );
        // Read the manager through the pointer published at install, after
        // the library's own calls, as a C caller may.
        let cursor: *mut u8 = (*dest).next_output_byte;
        let free_bytes: usize = (*dest).free_in_buffer;
        assert!(
            !cursor.is_null(),
            "no cursor after the encode ({free_bytes} bytes free)"
        );

        let stream: Vec<u8> = std::slice::from_raw_parts(*out_buffer, *out_size as usize).to_vec();
        drop(object);
        free((*out_buffer).cast::<c_void>());
        stream
    };
    stream
}

/// Decompress `stream` from memory, checking `cinfo->src` through the pointer
/// the install published, before and after the decode. Returns the pixels.
fn decompress_from_memory(stream: &[u8]) -> Vec<u8> {
    let object: Object<JpegDecompressPublic> = new_decompress();
    let cinfo: *mut JpegDecompressPublic = object.cinfo.as_ptr();
    let start: *const u8 = stream.as_ptr();
    // SAFETY: `object` is a live decompressor, and `stream` outlives it.
    unsafe {
        jpeg_mem_src(object.cv(), start, stream.len() as c_ulong);
        assert_eq!(take_raised(), None, "jpeg_mem_src raised");
        let src: *mut JpegSourceMgr = (*cinfo).src;
        assert!(!src.is_null(), "jpeg_mem_src installed no manager");
        // What upstream's install leaves (`jdatasrc.c:281-288`).
        assert_eq!((*src).next_input_byte, start);
        assert_eq!((*src).bytes_in_buffer, stream.len());
        assert!((*src).init_source.is_some(), "no init_source");
        assert!((*src).fill_input_buffer.is_some(), "no fill_input_buffer");
        assert!((*src).skip_input_data.is_some(), "no skip_input_data");
        assert!((*src).resync_to_restart.is_some(), "no resync_to_restart");
        assert!((*src).term_source.is_some(), "no term_source");

        assert_eq!(jpeg_read_header(object.cv(), 1), JPEG_HEADER_OK);
        assert_eq!(jpeg_start_decompress(object.cv()), 1);
        assert_eq!(take_raised(), None, "the header or start raised");
        let width: usize = (*cinfo).output_width as usize;
        let height: usize = (*cinfo).output_height as usize;
        assert_eq!(
            (width, height, (*cinfo).output_components),
            (WIDTH, HEIGHT, 1)
        );
        let mut pixels: Vec<u8> = vec![0; width * height];
        for row in pixels.chunks_exact_mut(width) {
            let mut row_ptr: *mut u8 = row.as_mut_ptr();
            assert_eq!(jpeg_read_scanlines(object.cv(), &mut row_ptr, 1), 1);
        }
        assert_eq!(jpeg_finish_decompress(object.cv()), 1);
        assert_eq!(take_raised(), None, "the decode raised");

        assert_eq!((*cinfo).src, src, "the manager moved");
        // A caller may read the window after the decode, for example to find
        // where the stream ended. Every byte of a well-formed stream lies in
        // the caller's buffer, so the window ends where that buffer does.
        let next: *const u8 = (*src).next_input_byte;
        let left: usize = (*src).bytes_in_buffer;
        assert!(
            next >= start && next.wrapping_add(left) == start.wrapping_add(stream.len()),
            "the window [{next:?} + {left}) is not a tail of the caller's buffer"
        );
        pixels
    }
}

/// Compress to memory and decompress from memory, reading each manager
/// through the pointer its install published, and check the lossless round
/// trip.
#[test]
fn published_managers_stay_usable_through_an_encode_and_a_decode() {
    let pixels: Vec<u8> = noise_image();
    let stream: Vec<u8> = compress_to_memory(&pixels);
    assert_eq!(&stream[..2], &[0xFF, 0xD8], "no SOI");
    assert_eq!(&stream[stream.len() - 2..], &[0xFF, 0xD9], "no EOI");
    assert!(
        decompress_from_memory(&stream) == pixels,
        "the lossless round trip changed pixels"
    );
}

/// Stock `djpeg` decodes the stream `jpeg_mem_dest` produced to the same
/// pixels (lossless, so exactly): the C cross-check for the encode above.
#[test]
#[cfg_attr(miri, ignore = "Miri cannot spawn a process")]
fn djpeg_decodes_the_mem_dest_stream_exactly() {
    let pixels: Vec<u8> = noise_image();
    let stream: Vec<u8> = compress_to_memory(&pixels);
    djpeg_decodes_to(&stream, &pixels);
}

/// The pinned oracle's `djpeg` (`LIBJPEG_TURBO_PREFIX`, exclusive when set)
/// decodes the stream to `pixels` (lossless, so exactly).
fn djpeg_decodes_to(stream: &[u8], pixels: &[u8]) {
    let oracle_is_provisioned: bool = std::env::var_os("LIBJPEG_TURBO_PREFIX").is_some();
    let Some(djpeg) = oracle_prefix::c_tool_path("djpeg") else {
        assert!(
            !oracle_is_provisioned,
            "LIBJPEG_TURBO_PREFIX is set but has no djpeg"
        );
        eprintln!("SKIP: C oracle `djpeg` not found");
        return;
    };
    let dir: tempfile::TempDir = tempfile::tempdir().expect("tempdir");
    let input: PathBuf = dir.path().join("noise.jpg");
    std::fs::write(&input, stream).expect("write the stream");
    let output: std::process::Output = std::process::Command::new(&djpeg)
        .arg("-pnm")
        .arg(&input)
        .output()
        .expect("run djpeg");
    assert!(
        output.status.success(),
        "djpeg failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let header: Vec<u8> = format!("P5\n{WIDTH} {HEIGHT}\n255\n").into_bytes();
    assert_eq!(
        &output.stdout[..header.len()],
        &header[..],
        "unexpected PGM header"
    );
    assert!(
        &output.stdout[header.len()..] == pixels,
        "djpeg decoded different pixels"
    );
}

/// A copy of `cinfo->dest` taken after one `jpeg_mem_dest` names the manager
/// after a second, which rewrites it in place over the new buffer, as
/// upstream's does (`jdatadst.c:259-290`).
#[test]
fn dest_pointer_held_across_a_second_jpeg_mem_dest() {
    let object: Object<JpegCompressPublic> = new_compress();
    let cinfo: *mut JpegCompressPublic = object.cinfo.as_ptr();
    let mut caller_buffer: Vec<u8> = vec![0; 1024];
    let mut first_buffer_slot: *mut u8 = std::ptr::null_mut();
    let mut first_size_slot: c_ulong = 0;
    let mut second_buffer_slot: *mut u8 = caller_buffer.as_mut_ptr();
    let mut second_size_slot: c_ulong = caller_buffer.len() as c_ulong;
    // Read only through these, as in `compress_to_memory`.
    let first_buffer: *mut *mut u8 = std::ptr::addr_of_mut!(first_buffer_slot);
    let first_size: *mut c_ulong = std::ptr::addr_of_mut!(first_size_slot);
    let second_buffer: *mut *mut u8 = std::ptr::addr_of_mut!(second_buffer_slot);
    let second_size: *mut c_ulong = std::ptr::addr_of_mut!(second_size_slot);
    // SAFETY: `object` is a live compressor; the buffers and sizes outlive it.
    unsafe {
        jpeg_mem_dest(object.cv(), first_buffer, first_size);
        let held: *mut JpegDestinationMgr = (*cinfo).dest;
        assert_eq!((*held).next_output_byte, *first_buffer);

        jpeg_mem_dest(object.cv(), second_buffer, second_size);
        assert_eq!(take_raised(), None, "a second jpeg_mem_dest raised");
        assert_eq!((*cinfo).dest, held, "the manager moved");
        assert_eq!((*held).next_output_byte, caller_buffer.as_mut_ptr());
        assert_eq!((*held).free_in_buffer, caller_buffer.len());
        assert!(
            (*held).empty_output_buffer.is_some(),
            "no empty_output_buffer"
        );
        drop(object);
        free((*first_buffer).cast::<c_void>());
    }
}

/// A copy of `cinfo->src` taken after one `jpeg_mem_src` names the manager
/// after a second, which rewrites it in place over the new buffer, as
/// upstream's does (`jdatasrc.c:270-288`).
#[test]
fn src_pointer_held_across_a_second_jpeg_mem_src() {
    let object: Object<JpegDecompressPublic> = new_decompress();
    let cinfo: *mut JpegDecompressPublic = object.cinfo.as_ptr();
    let first: [u8; 4] = [0xFF, 0xD8, 0xFF, 0xD9];
    let second: [u8; 6] = [0xFF, 0xD8, 0x00, 0x00, 0xFF, 0xD9];
    // SAFETY: `object` is a live decompressor; both buffers outlive it.
    unsafe {
        jpeg_mem_src(object.cv(), first.as_ptr(), first.len() as c_ulong);
        let held: *mut JpegSourceMgr = (*cinfo).src;
        assert_eq!((*held).next_input_byte, first.as_ptr());

        jpeg_mem_src(object.cv(), second.as_ptr(), second.len() as c_ulong);
        assert_eq!(take_raised(), None, "a second jpeg_mem_src raised");
        assert_eq!((*cinfo).src, held, "the manager moved");
        assert_eq!((*held).next_input_byte, second.as_ptr());
        assert_eq!((*held).bytes_in_buffer, second.len());
        assert!((*held).fill_input_buffer.is_some(), "no fill_input_buffer");
    }
    drop(object);
}

/// A `FILE *` for the stdio installs, closed on drop; drop it after the
/// object that holds it, since the setters' contract keeps the stream live
/// until the object is destroyed.
///
/// Natively it is a real stream on an empty file in its own temporary
/// directory. Miri cannot call `fopen`, so there it is a placeholder that is
/// never dereferenced: neither install nor destroy touches the file (only the
/// fill and empty callbacks do, and these tests run none), the shape
/// `capi_error_exit_destroys` uses for `jpeg_stdio_dest`.
struct StdioStream {
    file: *mut c_void,
    _dir: Option<tempfile::TempDir>,
}

impl StdioStream {
    fn open(mode: &CStr) -> Self {
        if cfg!(miri) {
            return Self {
                file: NonNull::<u64>::dangling().as_ptr().cast::<c_void>(),
                _dir: None,
            };
        }
        let dir: tempfile::TempDir = tempfile::tempdir().expect("tempdir");
        let path: PathBuf = dir.path().join("stream.jpg");
        std::fs::write(&path, b"").expect("create the stream's file");
        let file: *mut c_void = open_c_stream(&path, mode);
        assert!(!file.is_null(), "fopen failed on {}", path.display());
        Self {
            file,
            _dir: Some(dir),
        }
    }
}

impl Drop for StdioStream {
    fn drop(&mut self) {
        if !cfg!(miri) {
            // SAFETY: `file` came from `fopen` and is closed once, here.
            unsafe { fclose(self.file) };
        }
    }
}

/// A copy of `cinfo->src` taken after one `jpeg_stdio_src` names the manager
/// after a second, which upstream also lets reuse its manager
/// (`jdatasrc.c:222-240`).
#[test]
fn src_pointer_held_across_a_second_jpeg_stdio_src() {
    let first: StdioStream = StdioStream::open(c"rb");
    let second: StdioStream = StdioStream::open(c"rb");
    let object: Object<JpegDecompressPublic> = new_decompress();
    let cinfo: *mut JpegDecompressPublic = object.cinfo.as_ptr();
    // SAFETY: `object` is a live decompressor; both streams outlive it.
    unsafe {
        jpeg_stdio_src(object.cv(), first.file);
        assert_eq!(take_raised(), None, "jpeg_stdio_src raised");
        let held: *mut JpegSourceMgr = (*cinfo).src;
        assert!(!held.is_null(), "jpeg_stdio_src installed no manager");
        assert_eq!(
            (*held).bytes_in_buffer,
            0,
            "a fresh stdio window is not empty"
        );

        jpeg_stdio_src(object.cv(), second.file);
        assert_eq!(take_raised(), None, "a second jpeg_stdio_src raised");
        assert_eq!((*cinfo).src, held, "the manager moved");
        assert!(
            (*held).next_input_byte.is_null(),
            "the window was not reset"
        );
        assert_eq!((*held).bytes_in_buffer, 0, "the window was not reset");
        assert!((*held).init_source.is_some(), "no init_source");
        assert!((*held).fill_input_buffer.is_some(), "no fill_input_buffer");
    }
    drop(object);
}

/// A copy of `cinfo->dest` taken after one `jpeg_stdio_dest` names the
/// manager after a second, which upstream also lets reuse its manager
/// (`jdatadst.c:214-228`).
#[test]
fn dest_pointer_held_across_a_second_jpeg_stdio_dest() {
    let first: StdioStream = StdioStream::open(c"wb");
    let second: StdioStream = StdioStream::open(c"wb");
    let object: Object<JpegCompressPublic> = new_compress();
    let cinfo: *mut JpegCompressPublic = object.cinfo.as_ptr();
    // SAFETY: `object` is a live compressor; both streams outlive it.
    unsafe {
        jpeg_stdio_dest(object.cv(), first.file);
        assert_eq!(take_raised(), None, "jpeg_stdio_dest raised");
        let held: *mut JpegDestinationMgr = (*cinfo).dest;
        assert!(!held.is_null(), "jpeg_stdio_dest installed no manager");
        assert!((*held).init_destination.is_some(), "no init_destination");

        jpeg_stdio_dest(object.cv(), second.file);
        assert_eq!(take_raised(), None, "a second jpeg_stdio_dest raised");
        assert_eq!((*cinfo).dest, held, "the manager moved");
        assert!((*held).init_destination.is_some(), "no init_destination");
        assert!(
            (*held).empty_output_buffer.is_some(),
            "no empty_output_buffer"
        );
        assert!((*held).term_destination.is_some(), "no term_destination");
    }
    drop(object);
}

/// A copy of `cinfo->dest` taken after `jpeg_mem_dest` still reads the
/// manager after `jpeg_abort_compress`. Upstream's abort frees only the image
/// pool (`jcomapi.c:47-48`), so the permanent manager and the cursor
/// `jpeg_mem_dest` set stay as they were.
#[test]
fn dest_pointer_held_across_jpeg_abort_compress() {
    let object: Object<JpegCompressPublic> = new_compress();
    let cinfo: *mut JpegCompressPublic = object.cinfo.as_ptr();
    let mut caller_buffer: Vec<u8> = vec![0; 1024];
    let mut buffer_slot: *mut u8 = caller_buffer.as_mut_ptr();
    let mut size_slot: c_ulong = caller_buffer.len() as c_ulong;
    // Read only through these, as in `compress_to_memory`.
    let buffer: *mut *mut u8 = std::ptr::addr_of_mut!(buffer_slot);
    let size: *mut c_ulong = std::ptr::addr_of_mut!(size_slot);
    // SAFETY: `object` is a live compressor; the buffer and size outlive it.
    unsafe {
        jpeg_mem_dest(object.cv(), buffer, size);
        let held: *mut JpegDestinationMgr = (*cinfo).dest;
        assert_eq!((*held).next_output_byte, caller_buffer.as_mut_ptr());

        jpeg_abort_compress(object.cv());
        assert_eq!(take_raised(), None, "jpeg_abort_compress raised");
        assert_eq!((*cinfo).dest, held, "the manager moved");
        assert_eq!((*held).next_output_byte, caller_buffer.as_mut_ptr());
        assert_eq!((*held).free_in_buffer, caller_buffer.len());
        assert!(
            (*held).empty_output_buffer.is_some(),
            "no empty_output_buffer"
        );
        assert_eq!(*buffer, caller_buffer.as_mut_ptr(), "the out-pointer moved");
    }
    drop(object);
}

/// The caller keeps what `request_virt_sarray` and `request_virt_barray`
/// return until the image pool is freed. The next request and
/// `realize_virt_arrays` do not end these pointers.
#[test]
fn virtual_array_pointers_held_across_requests_and_realize() {
    let object: Object<JpegDecompressPublic> = new_decompress();
    // SAFETY: the calls of the memory manager in their documented order, on a
    // live decompressor. Every window is inside its array.
    unsafe {
        let memory: *mut JpegMemoryMgr = (*object.cinfo.as_ptr()).mem.cast();
        let request_samples = (*memory).request_virt_sarray.expect("request_virt_sarray");
        let request_blocks = (*memory).request_virt_barray.expect("request_virt_barray");
        let access_samples = (*memory).access_virt_sarray.expect("access_virt_sarray");
        let access_blocks = (*memory).access_virt_barray.expect("access_virt_barray");
        let arrays = [4, 8].map(|rows: u32| {
            (
                rows,
                request_samples(object.cv(), JPOOL_IMAGE, 1, 16, rows, 2),
                request_blocks(object.cv(), JPOOL_IMAGE, 1, 3, rows, 2),
            )
        });
        (*memory).realize_virt_arrays.expect("realize_virt_arrays")(object.cv());
        for (rows, samples, blocks) in arrays {
            for value in [0, 7] {
                let sample: *mut u8 =
                    (*access_samples(object.cv(), samples, rows - 2, 2, 1).add(1)).add(15);
                assert_eq!(sample.read(), value, "{rows} rows of samples");
                sample.write(7);
                let block = (*access_blocks(object.cv(), blocks, rows - 2, 2, 1).add(1)).add(2);
                assert_eq!((*block)[63], i16::from(value), "{rows} rows of blocks");
                (*block)[63] = 7;
            }
        }
    }
    assert_eq!(take_raised(), None);
}

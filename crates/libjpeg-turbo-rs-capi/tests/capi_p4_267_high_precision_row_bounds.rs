//! P4-267 (#717): the classic high-precision scanline readers must never
//! write past the row a caller sized from `output_width × output_components`.
//!
//! `jpeg12_read_scanlines` and `jpeg16_read_scanlines` copy the row the native
//! decode produced: the frame's full width and its own component count, in
//! libjpeg's default output colour space. `jpeg_calc_output_dimensions`, and
//! `jpeg_start_decompress` through it, publish the row the caller *asked for*:
//! `out_color_space` sets the component count, `quantize_colors` makes it one,
//! and `scale_num/scale_denom` narrow the width. A caller sizes its rows from
//! those published fields (`wrppm.c` does), so before the fix a
//! `JCS_GRAYSCALE` request from a colour frame wrote three samples into every
//! one-sample slot: a heap overflow in the caller.
//!
//! The same overrun had other ways in, each pinned below:
//! - a read before a successful `jpeg_start_decompress` (after a refused
//!   start, or on a reused handle whose published row is still the previous
//!   image's), which upstream refuses with `JERR_BAD_STATE`;
//! - a row republished after start;
//! - a crop the reads ignored or the start replaced: made before start,
//!   before the first read, or by the crop function of the other precision.
//!
//! Every row below is sized the way a libjpeg caller sizes it, and its last
//! sample sits flush against an inaccessible page where the platform allows
//! it (64-bit macOS, and 64-bit Linux on x86_64, aarch64 and riscv64), so an
//! overrun faults instead of passing. On other platforms a canary tail after
//! the row catches it instead.
//!
//! **Divergence, not parity.** Stock libjpeg-turbo *honours* the 12-bit lossy
//! requests refused here (djpeg 3.2.0 on `monkey12.jpg`: `-grayscale`,
//! `-scale 1/2` and `-colors 16` all succeed). Refusing them is the safe stand
//! in until P4-98 implements them, and closing P4-98 flips those tests. The
//! 16-bit lossless cases tested here match stock, compared with djpeg where
//! it has the option: lossless output allows no lossy colour conversion, so
//! grayscale or YCbCr from an RGB frame is `JERR_CONVERSION_NOTIMPL`
//! (`jdcolor.c`); quantization is `JERR_BAD_PRECISION` (`jdmaster.c`
//! quantizer selection); and scaling and raw-data output are switched off
//! (`jdmaster.c` `master_selection`). Not matched yet: upstream reorders
//! lossless RGB into the other RGB layouts (`JCS_EXT_BGR`, ...), which the
//! shim refuses (P4-98).
//!
//! Fixtures, all made by stock libjpeg-turbo 3.2.0:
//! - `p4_267_cmyk12_21x13.jpg`: 12-bit CMYK (Adobe transform 0), encoded by
//!   `examples/cmyk12_c_oracle.c encode 21 13 90 cmyk` from a gradient.
//! - `p4_267_cmyk12_21x13.stock-cmyk.i16le`: stock's rows for that file at
//!   its default `JCS_CMYK` request, 21 × 13 × 4 little-endian `i16`:
//!   `cmyk12_c_oracle decode` linked statically against Homebrew's
//!   `libjpeg.a` (3.2.0), with the client's `21 13 4` header line removed.
//!   djpeg writes no four-component format, so this is the C reference.
//! - `p4_267_rgb16_lossless_24x16.jpg`: 16-bit lossless RGB (Adobe transform
//!   0, component IDs `R`, `G`, `B`), `cjpeg -precision 16 -lossless 1` from
//!   a 16-bit gradient PPM.
//! - `p4_267_cmyk16_lossless_20x10.jpg`: 16-bit lossless CMYK (Adobe transform
//!   0), written through `jpeg16_write_scanlines` after
//!   `jpeg_set_colorspace(JCS_CMYK)` and `jpeg_enable_lossless(1, 0)` from
//!   [`cmyk16_gradient`]; `cjpeg` reads no four-component input.
//!
//! The YCbCr and YCCK frames are the two 16-bit fixtures with another Adobe
//! transform byte ([`with_adobe_transform`]): the same stored samples, which
//! libjpeg classifies as another colour space.

use std::cell::{Cell, RefCell};
use std::ffi::{c_int, c_long, c_ulong, c_void};
use std::fmt::Debug;
use std::path::{Path, PathBuf};
use std::process::Command;

use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg12_crop_scanline, jpeg12_read_scanlines, jpeg16_read_scanlines, jpeg_CreateDecompress,
    jpeg_abort_decompress, jpeg_calc_output_dimensions, jpeg_core_output_dimensions,
    jpeg_crop_scanline, jpeg_destroy_decompress, jpeg_finish_decompress, jpeg_mem_src,
    jpeg_read_header, jpeg_start_decompress, jpeg_start_output, jpeg_std_error,
    JpegDecompressPublic, JpegErrorMgr, JpegSourceMgr,
};

#[path = "../../../tests/helpers/oracle_prefix.rs"]
mod oracle_prefix;

const JPEG_HEADER_OK: c_int = 1;
const JCS_UNKNOWN: c_int = 0;
const JCS_GRAYSCALE: c_int = 1;
const JCS_RGB: c_int = 2;
const JCS_YCBCR: c_int = 3;
const JCS_CMYK: c_int = 4;
const JCS_YCCK: c_int = 5;
const JCS_EXT_RGB: c_int = 6;
/// `jpegint.h`: found SOS, ready for `jpeg_start_decompress`.
const DSTATE_READY: c_int = 202;
/// `jerror.h`: "Unsupported JPEG data precision %d".
const JERR_BAD_PRECISION: c_int = 16;
/// `jerror.h`: "Improper call to JPEG library in state %d".
const JERR_BAD_STATE: c_int = 21;
/// The rendered `JERR_BAD_STATE` for a read in `DSTATE_READY`.
const READ_BEFORE_START: &str = "Improper call to JPEG library in state 202";
/// `jerror.h`: "Buffer passed to JPEG library is too small".
const JERR_BUFFER_SIZE: c_int = 24;
/// `jerror.h`: "Unsupported color conversion request".
const JERR_CONVERSION_NOTIMPL: c_int = 28;
/// `jerror.h`: "Requested features are incompatible".
const JERR_NOTIMPL: c_int = 48;
/// `jerror.h`: "Invalid crop request".
const JERR_BAD_CROP_SPEC: c_int = 5;
/// `jerror.h`: "Image too wide for this implementation".
const JERR_WIDTH_OVERFLOW: c_int = 72;
/// `jpeglib.h` `JMSG_LENGTH_MAX`.
const JMSG_LENGTH_MAX: usize = 200;

/// libjpeg-turbo's own 12-bit test image: a 149×227 three-component photo.
static MONKEY12: &[u8] =
    include_bytes!("../../../references/libjpeg-turbo/testimages/monkey12.jpg");
static CMYK12: &[u8] = include_bytes!("fixtures/p4_267_cmyk12_21x13.jpg");
static CMYK12_STOCK_ROWS: &[u8] = include_bytes!("fixtures/p4_267_cmyk12_21x13.stock-cmyk.i16le");

/// Stock libjpeg-turbo 3.2.0's `JCS_CMYK` rows for [`CMYK12`].
fn cmyk12_stock_rows() -> Vec<i16> {
    CMYK12_STOCK_ROWS
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}
static RGB16: &[u8] = include_bytes!("fixtures/p4_267_rgb16_lossless_24x16.jpg");
static CMYK16: &[u8] = include_bytes!("fixtures/p4_267_cmyk16_lossless_20x10.jpg");
/// libjpeg-turbo's own 8-bit test image.
static TESTORIG: &[u8] =
    include_bytes!("../../../references/libjpeg-turbo/testimages/testorig.jpg");

/// A 12-bit decode only produces 0..=4095, so this cannot be a decoded sample.
const SENTINEL_12: i16 = -12_345;
/// Every `u16` is a possible 16-bit sample; a refusal must leave the row
/// holding this, and a whole row of it from a real decode is not plausible.
const SENTINEL_16: u16 = 0xBEEF;

thread_local! {
    static FIRED: Cell<bool> = const { Cell::new(false) };
    static MSG_CODE: Cell<c_int> = const { Cell::new(0) };
    static MESSAGE: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Records the first failure and its rendered text. The shim returns after
/// `error_exit` rather than requiring a `longjmp`, which is also the strictest
/// test of a refusal: the entry point itself must then write nothing.
unsafe extern "C" fn recording_error_exit(cinfo: *mut c_void) {
    if FIRED.with(|fired| fired.get()) {
        return;
    }
    // SAFETY: the error path reads only the leading `err` pointer and the
    // fields of the error manager it points at.
    unsafe {
        let err: *mut JpegErrorMgr = (cinfo as *const *mut JpegErrorMgr).read();
        let code: c_int = std::ptr::addr_of!((*err).msg_code).read();
        let mut text: [u8; JMSG_LENGTH_MAX] = [0; JMSG_LENGTH_MAX];
        if let Some(format_message) = std::ptr::addr_of!((*err).format_message).read() {
            format_message(cinfo, text.as_mut_ptr());
        }
        let end: usize = text.iter().position(|&b| b == 0).unwrap_or(text.len());
        FIRED.with(|fired| fired.set(true));
        MSG_CODE.with(|c| c.set(code));
        MESSAGE.with(|m| *m.borrow_mut() = String::from_utf8_lossy(&text[..end]).into_owned());
    }
}

fn clear_error() {
    FIRED.with(|fired| fired.set(false));
    MSG_CODE.with(|c| c.set(0));
    MESSAGE.with(|m| m.borrow_mut().clear());
}

/// `(code, rendered message)` of the first error since [`clear_error`].
fn take_error() -> Option<(c_int, String)> {
    let error: Option<(c_int, String)> = FIRED.with(|fired| fired.get()).then(|| {
        (
            MSG_CODE.with(|c| c.get()),
            MESSAGE.with(|m| m.borrow().clone()),
        )
    });
    clear_error();
    error
}

/// A classic decompressor over an in-memory stream, header already read.
struct Decompressor {
    cinfo: Box<JpegDecompressPublic>,
    _err: Box<JpegErrorMgr>,
}

impl Decompressor {
    fn new(jpeg: &'static [u8]) -> Self {
        clear_error();
        // SAFETY: both mirrors are plain C data for which all-zero is the state
        // `jpeg_std_error` / `jpeg_CreateDecompress` expect to overwrite.
        let mut err: Box<JpegErrorMgr> = Box::new(unsafe { std::mem::zeroed() });
        let mut cinfo: Box<JpegDecompressPublic> = Box::new(unsafe { std::mem::zeroed() });
        // SAFETY: the documented classic setup sequence; `jpeg` is `'static`.
        unsafe {
            let errp: *mut JpegErrorMgr = jpeg_std_error(&mut *err);
            (*errp).error_exit = Some(recording_error_exit);
            cinfo.err = errp;
            let cinfo_ptr: *mut c_void = &mut *cinfo as *mut JpegDecompressPublic as *mut c_void;
            jpeg_CreateDecompress(cinfo_ptr, 80, std::mem::size_of::<JpegDecompressPublic>());
            jpeg_mem_src(cinfo_ptr, jpeg.as_ptr(), jpeg.len() as c_ulong);
            assert_eq!(jpeg_read_header(cinfo_ptr, 1), JPEG_HEADER_OK);
        }
        assert_eq!(take_error(), None, "the header parses cleanly");
        Self { cinfo, _err: err }
    }

    fn ptr(&mut self) -> *mut c_void {
        &mut *self.cinfo as *mut JpegDecompressPublic as *mut c_void
    }

    fn start(&mut self) -> c_int {
        // SAFETY: a live decompressor whose header has been read.
        unsafe { jpeg_start_decompress(self.ptr()) }
    }

    fn calc_output_dimensions(&mut self) {
        // SAFETY: as above.
        unsafe { jpeg_calc_output_dimensions(self.ptr()) }
    }

    fn core_output_dimensions(&mut self) {
        // SAFETY: as above.
        unsafe { jpeg_core_output_dimensions(self.ptr()) }
    }

    fn assert_calc_refused_after_start(&mut self) {
        self.calc_output_dimensions();
        assert_eq!(
            take_error(),
            Some((
                JERR_BAD_STATE,
                "Improper call to JPEG library in state 205".to_string()
            ))
        );
    }

    /// Samples in one row as the caller sizes it: `output_width × output_components`.
    fn published_row_samples(&self) -> usize {
        self.cinfo.output_width as usize * self.cinfo.output_components as usize
    }

    fn read12(&mut self, row: &mut GuardedRow<i16>) -> u32 {
        let mut rows: [*mut i16; 1] = [row.as_mut_ptr()];
        // SAFETY: one row pointer to `published_row_samples()` samples; the
        // contract under test is that the shim writes no more than that.
        unsafe { jpeg12_read_scanlines(self.ptr(), rows.as_mut_ptr(), 1) }
    }

    fn read16(&mut self, row: &mut GuardedRow<u16>) -> u32 {
        let mut rows: [*mut u16; 1] = [row.as_mut_ptr()];
        // SAFETY: as in `read12`.
        unsafe { jpeg16_read_scanlines(self.ptr(), rows.as_mut_ptr(), 1) }
    }
}

impl Drop for Decompressor {
    fn drop(&mut self) {
        // SAFETY: created in `new`, destroyed exactly once.
        unsafe { jpeg_destroy_decompress(self.ptr()) };
    }
}

/// One output row of `len` samples whose last sample is the last accessible
/// byte before a `PROT_NONE` page (the platforms the `guard` module's `cfg`
/// names), or which is followed by a canary tail (elsewhere). The bytes before the row are canary too, so a
/// write that lands short of the row is caught as well.
struct GuardedRow<T: Copy + PartialEq + Debug> {
    storage: guard::Storage,
    len: usize,
    fill: T,
}

impl<T: Copy + PartialEq + Debug> GuardedRow<T> {
    fn new(len: usize, fill: T) -> Self {
        let storage: guard::Storage = guard::Storage::new(len * std::mem::size_of::<T>());
        let mut row: Self = Self { storage, len, fill };
        for i in 0..len {
            // SAFETY: `i < len` and the payload holds `len` samples, aligned
            // because the payload starts an even number of bytes before a page.
            unsafe { row.as_mut_ptr().add(i).write(fill) };
        }
        row
    }

    fn as_mut_ptr(&mut self) -> *mut T {
        self.storage.payload_mut() as *mut T
    }

    fn samples(&self) -> Vec<T> {
        let ptr: *const T = self.storage.payload() as *const T;
        // SAFETY: `len` initialised samples at an aligned address.
        (0..self.len)
            .map(|i| unsafe { ptr.add(i).read() })
            .collect()
    }

    fn untouched(&self) -> bool {
        self.samples().iter().all(|&s| s == self.fill)
    }

    fn assert_surroundings_intact(&self, what: &str) {
        assert!(
            self.storage.canaries_intact(),
            "{what}: the shim wrote outside the {}-sample row",
            self.len
        );
    }
}

#[cfg(all(
    target_pointer_width = "64",
    any(
        target_os = "macos",
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64"
            )
        )
    )
))]
mod guard {
    use std::ffi::{c_int, c_void};

    // `sys/mman.h`, checked against both: identical on macOS and Linux except
    // `MAP_ANONYMOUS` (macOS `MAP_ANON` 0x1000; Linux generic 0x20, which
    // x86_64, aarch64 and riscv64 use). `off_t` is 64-bit on these targets.
    const PROT_NONE: c_int = 0x0;
    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const MAP_PRIVATE: c_int = 0x02;
    #[cfg(target_os = "macos")]
    const MAP_ANONYMOUS: c_int = 0x1000;
    #[cfg(target_os = "linux")]
    const MAP_ANONYMOUS: c_int = 0x20;
    const CANARY: u8 = 0xA5;

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn getpagesize() -> c_int;
    }

    /// `[slack canary][payload][PROT_NONE page]`.
    pub struct Storage {
        base: *mut u8,
        map_len: usize,
        slack: usize,
    }

    impl Storage {
        pub fn new(payload_bytes: usize) -> Self {
            // SAFETY: plain libc calls on a fresh private anonymous mapping.
            unsafe {
                let page: usize = getpagesize() as usize;
                // `/ page + 1`, never a round-up: a payload that is a page
                // multiple would otherwise get zero slack, and the leading
                // canary would check nothing.
                let data_pages: usize = payload_bytes / page + 1;
                let map_len: usize = (data_pages + 1) * page;
                let base: *mut c_void = mmap(
                    std::ptr::null_mut(),
                    map_len,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                );
                assert!(base as isize != -1, "mmap failed");
                let base: *mut u8 = base as *mut u8;
                let guard: *mut u8 = base.add(data_pages * page);
                assert_eq!(mprotect(guard as *mut c_void, page, PROT_NONE), 0);
                let slack: usize = data_pages * page - payload_bytes;
                assert!(slack > 0, "the leading canary needs room");
                std::ptr::write_bytes(base, CANARY, slack);
                Self {
                    base,
                    map_len,
                    slack,
                }
            }
        }

        pub fn payload(&self) -> *const u8 {
            // SAFETY: `slack` is within the mapping.
            unsafe { self.base.add(self.slack) }
        }

        pub fn payload_mut(&mut self) -> *mut u8 {
            // SAFETY: as above; the mapping is writable.
            unsafe { self.base.add(self.slack) }
        }

        /// The leading slack is intact; anything past the payload faults.
        pub fn canaries_intact(&self) -> bool {
            // SAFETY: the slack bytes are mapped and initialised.
            (0..self.slack).all(|i| unsafe { self.base.add(i).read() } == CANARY)
        }
    }

    impl Drop for Storage {
        fn drop(&mut self) {
            // SAFETY: the mapping made in `new`.
            unsafe { munmap(self.base as *mut c_void, self.map_len) };
        }
    }
}

#[cfg(not(all(
    target_pointer_width = "64",
    any(
        target_os = "macos",
        all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64"
            )
        )
    )
)))]
mod guard {
    const CANARY: u8 = 0xA5;
    /// Leading and trailing canary, each larger than any overrun this file
    /// provokes (at most a whole 149 × 3-sample `monkey12.jpg` row, 894
    /// bytes, written into a narrower one).
    const PAD: usize = 64 * 1024;

    /// `[canary][payload][canary]`, the portable fallback for a guard page.
    pub struct Storage {
        bytes: Vec<u64>,
        payload_bytes: usize,
    }

    impl Storage {
        pub fn new(payload_bytes: usize) -> Self {
            let total: usize = PAD + payload_bytes + PAD;
            let mut bytes: Vec<u64> = vec![0; total.div_ceil(8)];
            // SAFETY: `total` bytes lie inside the `u64` vector.
            unsafe { std::ptr::write_bytes(bytes.as_mut_ptr() as *mut u8, CANARY, total) };
            Self {
                bytes,
                payload_bytes,
            }
        }

        pub fn payload(&self) -> *const u8 {
            // SAFETY: `PAD` is within the vector; `PAD` is 8-aligned.
            unsafe { (self.bytes.as_ptr() as *const u8).add(PAD) }
        }

        pub fn payload_mut(&mut self) -> *mut u8 {
            // SAFETY: as above, through the vector's writable pointer.
            unsafe { (self.bytes.as_mut_ptr() as *mut u8).add(PAD) }
        }

        pub fn canaries_intact(&self) -> bool {
            let base: *const u8 = self.bytes.as_ptr() as *const u8;
            let after: usize = PAD + self.payload_bytes;
            // SAFETY: both ranges lie inside the vector.
            (0..PAD).all(|i| unsafe { base.add(i).read() } == CANARY)
                && (after..after + PAD).all(|i| unsafe { base.add(i).read() } == CANARY)
        }
    }
}

/// Asserts a request the shim cannot honour is refused by `jpeg_start_decompress`
/// with `code`/`message`, leaving the state where it was, and that a read after
/// it is refused as a read before start (upstream's `JERR_BAD_STATE`) and
/// writes nothing into — or around — a row sized as the caller sizes it.
fn assert_refused_12(dec: &mut Decompressor, code: c_int, message: &str, what: &str) {
    assert_start_refused(dec, code, message, what);
    assert_read_refused_12(dec, JERR_BAD_STATE, READ_BEFORE_START, what);
}

fn assert_start_refused(dec: &mut Decompressor, code: c_int, message: &str, what: &str) {
    let started: c_int = dec.start();
    assert_eq!(
        take_error(),
        Some((code, message.to_string())),
        "{what}: jpeg_start_decompress"
    );
    assert_eq!(started, 0, "{what}: a refused start returns FALSE");
    assert_eq!(
        dec.cinfo.global_state, DSTATE_READY,
        "{what}: a refused start leaves the state alone"
    );
}

/// A 12-bit read refused with `code`/`message` that writes nothing into, or
/// around, a row sized from the published `output_width × output_components`.
fn assert_read_refused_12(dec: &mut Decompressor, code: c_int, message: &str, what: &str) {
    let scanline_before: u32 = dec.cinfo.output_scanline;
    let mut row: GuardedRow<i16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_12);
    let produced: u32 = dec.read12(&mut row);
    assert_eq!(
        take_error(),
        Some((code, message.to_string())),
        "{what}: jpeg12_read_scanlines"
    );
    assert_eq!(produced, 0, "{what}: a refused read returns no rows");
    assert!(row.untouched(), "{what}: a refused read must write nothing");
    row.assert_surroundings_intact(what);
    assert_eq!(
        dec.cinfo.output_scanline, scanline_before,
        "{what}: no row was consumed"
    );
}

fn assert_refused_16(dec: &mut Decompressor, code: c_int, message: &str, what: &str) {
    assert_start_refused(dec, code, message, what);
    assert_read_refused_16(dec, JERR_BAD_STATE, READ_BEFORE_START, what);
}

/// The 16-bit counterpart of [`assert_read_refused_12`].
fn assert_read_refused_16(dec: &mut Decompressor, code: c_int, message: &str, what: &str) {
    let scanline_before: u32 = dec.cinfo.output_scanline;
    let mut row: GuardedRow<u16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_16);
    let produced: u32 = dec.read16(&mut row);
    assert_eq!(
        take_error(),
        Some((code, message.to_string())),
        "{what}: jpeg16_read_scanlines"
    );
    assert_eq!(produced, 0, "{what}: a refused read returns no rows");
    assert!(row.untouched(), "{what}: a refused read must write nothing");
    row.assert_surroundings_intact(what);
    assert_eq!(
        dec.cinfo.output_scanline, scanline_before,
        "{what}: no row was consumed"
    );
}

// ---------------------------------------------------------------------------
// 12-bit lossy: requests the native decode cannot honour are refused.
// Stock honours each of these; closing P4-98 flips them.
// ---------------------------------------------------------------------------

/// Issue #717 acceptance: `JCS_GRAYSCALE` from a three-component 12-bit frame
/// (`djpeg -grayscale` linked against the shim). Before the fix the read
/// wrote 149 × 3 samples into the 149-sample row `output_components = 1` asks
/// for.
#[test]
fn twelve_bit_grayscale_from_a_colour_frame_is_refused_before_any_row() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    assert_eq!(dec.cinfo.num_components, 3);
    dec.cinfo.out_color_space = JCS_GRAYSCALE;
    assert_refused_12(
        &mut dec,
        JERR_CONVERSION_NOTIMPL,
        "Unsupported color conversion request",
        "12-bit JCS_GRAYSCALE from YCbCr",
    );
}

/// The same request through another lifecycle: rows sized by
/// `jpeg_calc_output_dimensions` (what `wrppm.c`'s `jinit_write_ppm` does) and
/// read without `jpeg_start_decompress`. Upstream refuses any read before start
/// with `JERR_BAD_STATE` (`jdapistd.c`); the shim accepted one straight after
/// the header and wrote three samples into each one-sample slot.
#[test]
fn twelve_bit_read_before_start_is_refused_like_libjpeg() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    dec.cinfo.out_color_space = JCS_GRAYSCALE;
    dec.calc_output_dimensions();
    assert_eq!(dec.cinfo.output_components, 1);
    assert_read_refused_12(
        &mut dec,
        JERR_BAD_STATE,
        READ_BEFORE_START,
        "12-bit JCS_GRAYSCALE, read without start",
    );
}

/// A refused start publishes the refused request's row (75 pixels for
/// `scale 1/2`) and leaves the state alone. Correcting the request and reading
/// without starting again used to pass the request check and copy the full
/// 149-pixel row into the 75-pixel row the caller sized.
#[test]
fn twelve_bit_read_after_a_refused_start_is_refused() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    dec.cinfo.scale_num = 1;
    dec.cinfo.scale_denom = 2;
    assert_start_refused(
        &mut dec,
        JERR_NOTIMPL,
        "Requested features are incompatible",
        "12-bit scale 1/2",
    );
    assert_eq!(dec.cinfo.output_width, 75, "the row the caller sized");
    dec.cinfo.scale_denom = 1;
    assert_read_refused_12(
        &mut dec,
        JERR_BAD_STATE,
        READ_BEFORE_START,
        "12-bit read after a refused start, request corrected",
    );
}

/// After `jpeg_read_header` on a reused handle the published fields still
/// describe the previous image: only `jpeg_calc_output_dimensions` and
/// `jpeg_start_decompress` set them, upstream as here. A read before the new
/// start used to copy the new image's 149 × 3-sample rows into rows sized from
/// the previous 16 × 1.
#[test]
fn twelve_bit_reused_handle_read_before_start_is_refused() {
    let gray: &'static [u8] = small_gray_12bit();
    let mut dec: Decompressor = Decompressor::new(gray);
    assert_eq!(dec.start(), 1);
    assert_eq!(read_all_12(&mut dec).len(), 16 * 16);
    // SAFETY: a decompressor that has read every row; `MONKEY12` is `'static`.
    unsafe {
        jpeg_finish_decompress(dec.ptr());
        jpeg_mem_src(dec.ptr(), MONKEY12.as_ptr(), MONKEY12.len() as c_ulong);
        assert_eq!(jpeg_read_header(dec.ptr(), 1), JPEG_HEADER_OK);
    }
    assert_eq!(take_error(), None);
    assert_eq!(
        (dec.cinfo.output_width, dec.cinfo.output_components),
        (16, 1),
        "the previous image's row is still published"
    );
    assert_read_refused_12(
        &mut dec,
        JERR_BAD_STATE,
        READ_BEFORE_START,
        "12-bit read on a reused handle before start",
    );
}

/// `jpeg_calc_output_dimensions` called again after a successful start, for a
/// narrower row, is refused as upstream refuses it (the shim accepted it until
/// P4-353) and publishes nothing. `jpeg_core_output_dimensions` can be called
/// in any state, and the read holds its copy to the published fields, whatever
/// last set them.
#[test]
fn twelve_bit_rows_republished_after_start_are_never_overrun() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    let (width, components): (u32, c_int) = (dec.cinfo.output_width, dec.cinfo.output_components);
    dec.cinfo.out_color_space = JCS_GRAYSCALE;
    dec.cinfo.scale_denom = 2;
    dec.assert_calc_refused_after_start();
    assert_eq!(
        (dec.cinfo.output_width, dec.cinfo.output_components),
        (width, components)
    );
    dec.core_output_dimensions();
    assert_eq!(dec.cinfo.output_width, width.div_ceil(2));
    assert_read_refused_12(
        &mut dec,
        JERR_BUFFER_SIZE,
        "Buffer passed to JPEG library is too small",
        "12-bit row republished at half its width after start",
    );
}

/// `JCS_RGB` from a CMYK frame: three samples sized, four produced.
#[test]
fn twelve_bit_rgb_from_a_cmyk_frame_is_refused() {
    let mut dec: Decompressor = Decompressor::new(CMYK12);
    assert_eq!(dec.cinfo.num_components, 4);
    dec.cinfo.out_color_space = JCS_RGB;
    assert_refused_12(
        &mut dec,
        JERR_CONVERSION_NOTIMPL,
        "Unsupported color conversion request",
        "12-bit JCS_RGB from CMYK",
    );
}

/// A request with the same row size but a different colour space is not an
/// overflow, but returning RGB for `JCS_YCbCr` would ignore the option; the
/// replacement gate says an unsupported option is implemented or refused.
#[test]
fn twelve_bit_same_size_different_colour_space_is_refused() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    dec.cinfo.out_color_space = JCS_YCBCR;
    assert_refused_12(
        &mut dec,
        JERR_CONVERSION_NOTIMPL,
        "Unsupported color conversion request",
        "12-bit JCS_YCbCr from YCbCr",
    );
}

/// `scale 1/2` publishes a 75-pixel row; the native decode is 149 wide.
#[test]
fn twelve_bit_scaling_is_refused() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    dec.cinfo.scale_num = 1;
    dec.cinfo.scale_denom = 2;
    assert_refused_12(
        &mut dec,
        JERR_NOTIMPL,
        "Requested features are incompatible",
        "12-bit scale 1/2",
    );
    assert_eq!(dec.cinfo.output_width, 75, "the row the caller sized");
}

/// `quantize_colors` publishes one component (a colormap index).
#[test]
fn twelve_bit_colour_quantization_is_refused() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    dec.cinfo.quantize_colors = 1;
    assert_refused_12(
        &mut dec,
        JERR_NOTIMPL,
        "Requested features are incompatible",
        "12-bit quantize_colors",
    );
    assert_eq!(dec.cinfo.output_components, 1, "the row the caller sized");
}

/// `jpeg12_crop_scanline` called where libjpeg requires it — after start,
/// before the first read — must leave the reads writing no more than the
/// width it reports back. Before the fix it returned without touching
/// anything when no read had decoded yet, and the read then wrote the full
/// 149-pixel row into a row sized from the returned 32.
#[test]
fn twelve_bit_crop_before_the_first_read_bounds_every_row() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    let mut xoffset: u32 = 16;
    let mut width: u32 = 32;
    // SAFETY: a started decompressor and two live out-parameters.
    unsafe { jpeg12_crop_scanline(dec.ptr(), &mut xoffset, &mut width) };
    assert_eq!(take_error(), None);
    // The window lies inside the 149-pixel row, so it is honoured as asked
    // (not yet widened to an iMCU boundary as upstream does: P4-98).
    assert_eq!((xoffset, width), (16, 32), "the honoured window");
    assert_eq!(dec.cinfo.output_width, 32, "the published row");
    // Every row of the window, so the comparisons below cover the whole
    // image rather than whatever prefix a regression publishes.
    assert_eq!(dec.cinfo.output_height, 227, "the published height");
    let components: usize = dec.cinfo.output_components as usize;
    let mut cropped: Vec<i16> = Vec::new();
    for y in 0..dec.cinfo.output_height as usize {
        let mut row: GuardedRow<i16> = GuardedRow::new(width as usize * components, SENTINEL_12);
        assert_eq!(dec.read12(&mut row), 1, "row {y}");
        assert_eq!(take_error(), None, "row {y}");
        row.assert_surroundings_intact("12-bit crop");
        cropped.extend(row.samples());
    }
    assert_eq!(cropped.len(), 227 * 32 * components, "every row was read");
    assert_interior_is_the_window_of_the_full_decode(&cropped, 16);
    // Measured with djpeg 3.2.0: 1,250 of the 21,792 samples, at most 53 apart.
    assert_matches_djpeg_crop_of_monkey12(&cropped, 1250, 53);
}

/// The window both crop tests select on `monkey12.jpg`, as djpeg's `-crop`
/// spells it.
const MONKEY12_CROP: &str = "32x227+16+0";

/// Checks that every column of `cropped` but the first and last — whole rows
/// of a 32-column window of `monkey12.jpg` — is the full decode's at column
/// `xoffset`. The two edge columns are left to
/// [`assert_matches_djpeg_crop_of_monkey12`], because stock does not cut them
/// from the full decode.
fn assert_interior_is_the_window_of_the_full_decode(cropped: &[i16], xoffset: usize) {
    let full: libjpeg_turbo_rs::precision::Image12 =
        libjpeg_turbo_rs::precision::decompress_12bit(MONKEY12).expect("native 12-bit decode");
    let (width, components): (usize, usize) = (32, full.num_components);
    assert_eq!(cropped.len() % (width * components), 0, "whole rows");
    for (y, row) in cropped.chunks_exact(width * components).enumerate() {
        let start: usize = (y * full.width + xoffset + 1) * components;
        assert_eq!(
            row[components..(width - 1) * components],
            full.data[start..start + (width - 2) * components],
            "row {y}: the interior is the full decode's from column {xoffset}"
        );
    }
}

/// Checks the first rows of the `MONKEY12_CROP` window, `cropped`, against
/// `djpeg -crop`. Stock treats the window's edges as the image's for fancy
/// upsampling, so its first and last columns differ from the full decode's,
/// which the shim cuts the window from; matching them is P4-98's. Every
/// column between them must be identical, and the edge columns may differ in
/// at most `max_edge_diffs` samples, each at most `max_edge_gap` apart.
fn assert_matches_djpeg_crop_of_monkey12(
    cropped: &[i16],
    max_edge_diffs: usize,
    max_edge_gap: u16,
) {
    let Some(out) = djpeg_with(&["-pnm", "-crop", MONKEY12_CROP], MONKEY12, "monkey12") else {
        return;
    };
    assert!(out.status.success(), "djpeg -crop");
    let (crop_width, crop_height, channels, expected) = parse_wide_pnm(&out.stdout);
    assert_eq!((crop_width, crop_height, channels), (32, 227, 3));
    let rows: usize = cropped.len() / (crop_width * channels);
    assert_eq!(cropped.len(), rows * crop_width * channels, "whole rows");
    let interior_differing: usize = (0..rows)
        .flat_map(|y| (1..crop_width - 1).map(move |x| (y, x)))
        .flat_map(|(y, x)| (0..channels).map(move |k| (y * crop_width + x) * channels + k))
        .filter(|&i| cropped[i] as u16 != expected[i])
        .count();
    assert_eq!(
        interior_differing, 0,
        "interior samples differing from djpeg -crop"
    );
    let edge_diffs: Vec<u16> = (0..rows)
        .flat_map(|y| [0, crop_width - 1].map(move |x| (y, x)))
        .flat_map(|(y, x)| (0..channels).map(move |k| (y * crop_width + x) * channels + k))
        .map(|i| (cropped[i] as u16).abs_diff(expected[i]))
        .filter(|&d| d != 0)
        .collect();
    let edge_max: u16 = edge_diffs.iter().copied().max().unwrap_or(0);
    assert!(
        edge_diffs.len() <= max_edge_diffs && edge_max <= max_edge_gap,
        "edge samples differing from djpeg -crop: {} (measured {max_edge_diffs}), at most {edge_max} apart (measured {max_edge_gap})",
        edge_diffs.len()
    );
}

/// `jpeg12_crop_scanline(cinfo, x, w)`; returns the values written back.
fn crop12(dec: &mut Decompressor, x: u32, w: u32) -> (u32, u32) {
    let (mut xoffset, mut width): (u32, u32) = (x, w);
    // SAFETY: a live decompressor and two live out-parameters.
    unsafe { jpeg12_crop_scanline(dec.ptr(), &mut xoffset, &mut width) };
    (xoffset, width)
}

/// libjpeg allows the crop only between `jpeg_start_decompress` and the first
/// read (`jdapistd.c`: `JERR_BAD_STATE`). A crop before start used to publish
/// the 32-pixel window, which the start then replaced with the full 149-pixel
/// row: a caller that had sized its rows from the crop got 447 samples
/// written into each 96-sample row.
#[test]
fn twelve_bit_crop_before_start_is_refused_like_libjpeg() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    let published_width: u32 = dec.cinfo.output_width;
    assert_eq!(
        crop12(&mut dec, 16, 32),
        (16, 32),
        "out-parameters untouched"
    );
    assert_eq!(
        take_error(),
        Some((JERR_BAD_STATE, READ_BEFORE_START.to_string()))
    );
    assert_eq!(dec.cinfo.output_width, published_width, "nothing published");
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    assert_eq!(
        dec.cinfo.output_width, 149,
        "the refused window was not kept"
    );
    let mut row: GuardedRow<i16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_12);
    assert_eq!(dec.read12(&mut row), 1);
    assert_eq!(take_error(), None);
    row.assert_surroundings_intact("12-bit row after a refused pre-start crop");
}

/// Nor after the first read: a narrower window then would shrink rows the
/// caller has already sized, and a wider one would outgrow them.
#[test]
fn twelve_bit_crop_after_the_first_read_is_refused_like_libjpeg() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    let mut first: GuardedRow<i16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_12);
    assert_eq!(dec.read12(&mut first), 1);
    assert_eq!(take_error(), None);
    crop12(&mut dec, 16, 32);
    assert_eq!(
        take_error(),
        Some((
            JERR_BAD_STATE,
            "Improper call to JPEG library in state 205".to_string()
        ))
    );
    assert_eq!(
        dec.cinfo.output_width, 149,
        "the published row is unchanged"
    );
    let mut next: GuardedRow<i16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_12);
    assert_eq!(dec.read12(&mut next), 1);
    assert_eq!(take_error(), None);
    next.assert_surroundings_intact("12-bit row after a refused late crop");
}

/// A window must lie inside the current `output_width` and be non-empty
/// (`JERR_WIDTH_OVERFLOW`), and the out-parameters must be present
/// (`JERR_BAD_CROP_SPEC`); the shim used to clamp the first silently and
/// ignore the second.
#[test]
fn twelve_bit_crop_outside_the_row_or_without_out_parameters_is_refused() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    for (x, w) in [(140, 32), (0, 150), (149, 1), (16, 0)] {
        assert_eq!(crop12(&mut dec, x, w), (x, w), "({x}, {w}): out-parameters");
        assert_eq!(
            take_error(),
            Some((
                JERR_WIDTH_OVERFLOW,
                "Image too wide for this implementation".to_string()
            )),
            "({x}, {w})"
        );
    }
    let mut width: u32 = 32;
    // SAFETY: a NULL `xoffset` is the case under test; `width` is live.
    unsafe { jpeg12_crop_scanline(dec.ptr(), std::ptr::null_mut(), &mut width) };
    assert_eq!(
        take_error(),
        Some((JERR_BAD_CROP_SPEC, "Invalid crop request".to_string()))
    );
    assert_eq!(
        dec.cinfo.output_width, 149,
        "the published row is unchanged"
    );
}

/// A crop to the whole current width changes nothing, and upstream checks a
/// second crop against the width the first one published: after `(16, 32)`,
/// `(0, 32)` keeps the window at column 16 and `(32, 32)` overflows.
#[test]
fn twelve_bit_second_crop_is_checked_against_the_first() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    assert_eq!(crop12(&mut dec, 0, 149), (0, 149));
    assert_eq!(take_error(), None);
    assert_eq!(dec.cinfo.output_width, 149);
    assert_eq!(crop12(&mut dec, 16, 32), (16, 32));
    assert_eq!(take_error(), None);
    assert_eq!(crop12(&mut dec, 0, 32), (0, 32));
    assert_eq!(take_error(), None);
    assert_eq!(crop12(&mut dec, 32, 32), (32, 32));
    assert_eq!(
        take_error(),
        Some((
            JERR_WIDTH_OVERFLOW,
            "Image too wide for this implementation".to_string()
        ))
    );
    assert_eq!(dec.cinfo.output_width, 32);
    let mut row: GuardedRow<i16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_12);
    assert_eq!(dec.read12(&mut row), 1);
    assert_eq!(take_error(), None);
    row.assert_surroundings_intact("12-bit row after a second crop");
    // The window still starts at column 16: its interior is the full
    // decode's from there, and the row matches `djpeg -crop`'s first row
    // (measured with djpeg 3.2.0: 6 edge samples differ, at most 14 apart).
    assert_interior_is_the_window_of_the_full_decode(&row.samples(), 16);
    assert_matches_djpeg_crop_of_monkey12(&row.samples(), 6, 14);
}

/// Each read entry point refuses data of the other precision first, with
/// `JERR_BAD_PRECISION` (`jdapistd.c` `jpeg_read_scanlines`); the 16-bit read
/// on a 12-bit decompressor used to fail with only a private message.
#[test]
fn reads_of_the_other_precision_are_refused_like_libjpeg() {
    let mut twelve: Decompressor = Decompressor::new(MONKEY12);
    assert_eq!(twelve.start(), 1);
    assert_eq!(take_error(), None);
    assert_read_refused_16(
        &mut twelve,
        JERR_BAD_PRECISION,
        "Unsupported JPEG data precision 12",
        "jpeg16_read_scanlines on 12-bit data",
    );
    let mut sixteen: Decompressor = Decompressor::new(RGB16);
    assert_eq!(sixteen.start(), 1);
    assert_eq!(take_error(), None);
    assert_read_refused_12(
        &mut sixteen,
        JERR_BAD_PRECISION,
        "Unsupported JPEG data precision 16",
        "jpeg12_read_scanlines on 16-bit data",
    );
}

/// A second `jpeg_start_decompress` once reading has begun is refused with
/// `JERR_BAD_STATE`, as upstream refuses it (P4-298, closed with P4-353), and
/// leaves the crop window alone that the caller sized its rows from. Master
/// selection runs only on the first call, in `DSTATE_READY`. While the shim
/// accepted this call, running the P4-267 checks in it copied 149-pixel rows
/// into rows sized for the 32-pixel window.
#[test]
fn twelve_bit_second_start_after_a_read_keeps_the_crop_window() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    let mut xoffset: u32 = 16;
    let mut width: u32 = 32;
    // SAFETY: a started decompressor and two live out-parameters.
    unsafe { jpeg12_crop_scanline(dec.ptr(), &mut xoffset, &mut width) };
    assert_eq!(take_error(), None);
    let row_samples: usize = dec.published_row_samples();
    assert_eq!(row_samples, 32 * 3, "the cropped row");
    let mut first: GuardedRow<i16> = GuardedRow::new(row_samples, SENTINEL_12);
    assert_eq!(dec.read12(&mut first), 1);
    assert_eq!(take_error(), None);
    first.assert_surroundings_intact("first cropped row");

    assert_eq!(dec.start(), 0);
    assert_eq!(
        take_error(),
        Some((
            JERR_BAD_STATE,
            "Improper call to JPEG library in state 205".to_string()
        ))
    );
    assert_eq!(dec.cinfo.output_width, 32, "the published row after start");
    let mut next: GuardedRow<i16> = GuardedRow::new(row_samples, SENTINEL_12);
    assert_eq!(dec.read12(&mut next), 1);
    assert_eq!(take_error(), None);
    next.assert_surroundings_intact("cropped row after a second start");
}

/// Reads require `DSTATE_SCANNING`, which upstream's buffered-image
/// decompressor reaches through `jpeg_start_output` (`jdapistd.c`
/// `output_pass_setup`) and this shim's already at start (P4-104), so that
/// output pass must still deliver every row, the same rows as a single-pass
/// decode.
#[test]
fn twelve_bit_buffered_image_output_pass_reads_every_row() {
    let mut single_pass: Decompressor = Decompressor::new(MONKEY12);
    assert_eq!(single_pass.start(), 1);
    assert_eq!(take_error(), None);
    let expected: Vec<i16> = read_all_12(&mut single_pass);

    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    dec.cinfo.buffered_image = 1;
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    let scan: c_int = dec.cinfo.input_scan_number;
    // SAFETY: a started buffered-image decompressor.
    assert_eq!(unsafe { jpeg_start_output(dec.ptr(), scan) }, 1);
    assert_eq!(take_error(), None);
    assert_eq!(read_all_12(&mut dec), expected);
}

/// `jpeg12_crop_scanline` on a 16-bit decompressor used to return silently,
/// leaving the caller with the width it asked for while `jpeg16_read_scanlines`
/// kept copying whole rows: 72 samples into a row sized for 24. Upstream
/// refuses it with `JERR_BAD_PRECISION`.
#[test]
fn twelve_bit_crop_on_a_sixteen_bit_decompressor_is_refused() {
    let mut dec: Decompressor = Decompressor::new(RGB16);
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    let mut xoffset: u32 = 0;
    let mut width: u32 = 8;
    // SAFETY: a started decompressor and two live out-parameters.
    unsafe { jpeg12_crop_scanline(dec.ptr(), &mut xoffset, &mut width) };
    assert_eq!(
        take_error(),
        Some((
            JERR_BAD_PRECISION,
            "Unsupported JPEG data precision 16".to_string()
        ))
    );
    assert_eq!(dec.cinfo.output_width, 24, "the published row is unchanged");
    let mut row: GuardedRow<u16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_16);
    assert_eq!(dec.read16(&mut row), 1);
    assert_eq!(take_error(), None);
    row.assert_surroundings_intact("16-bit row after a refused 12-bit crop");
}

/// The same on an 8-bit decompressor, whose reads ignore the 12-bit window.
#[test]
fn twelve_bit_crop_on_an_eight_bit_decompressor_is_refused() {
    let mut dec: Decompressor = Decompressor::new(TESTORIG);
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    let published_width: u32 = dec.cinfo.output_width;
    let mut xoffset: u32 = 0;
    let mut width: u32 = 8;
    // SAFETY: as above.
    unsafe { jpeg12_crop_scanline(dec.ptr(), &mut xoffset, &mut width) };
    assert_eq!(
        take_error(),
        Some((
            JERR_BAD_PRECISION,
            "Unsupported JPEG data precision 8".to_string()
        ))
    );
    assert_eq!(dec.cinfo.output_width, published_width);
}

/// The 8-bit `jpeg_crop_scanline` on a 12-bit decompressor returned a narrowed
/// width that `jpeg12_read_scanlines` ignores, so a caller sizing its rows from
/// it was overrun. Upstream refuses it with `JERR_BAD_PRECISION`.
#[test]
fn eight_bit_crop_on_a_twelve_bit_decompressor_is_refused() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    let mut xoffset: u32 = 16;
    let mut width: u32 = 32;
    // SAFETY: as above.
    unsafe { jpeg_crop_scanline(dec.ptr(), &mut xoffset, &mut width) };
    assert_eq!(
        take_error(),
        Some((
            JERR_BAD_PRECISION,
            "Unsupported JPEG data precision 12".to_string()
        ))
    );
    assert_eq!(
        dec.cinfo.output_width, 149,
        "the published row is unchanged"
    );
    let mut row: GuardedRow<i16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_12);
    assert_eq!(dec.read12(&mut row), 1);
    assert_eq!(take_error(), None);
    row.assert_surroundings_intact("12-bit row after a refused 8-bit crop");
}

/// A suspending source manager that has delivered `data[..limit]`: past it,
/// `fill_input_buffer` returns FALSE, libjpeg's "no more bytes yet".
/// `pub_mgr` comes first, so `cinfo.src` and this struct share an address.
#[repr(C)]
struct SuspendingSource {
    pub_mgr: JpegSourceMgr,
    data: &'static [u8],
    served: usize,
    limit: usize,
}

unsafe extern "C" fn fill_until_limit(cinfo: *mut c_void) -> c_int {
    // SAFETY: `src` is the live `SuspendingSource` the test installed.
    unsafe {
        let src: *mut SuspendingSource =
            (*(cinfo as *mut JpegDecompressPublic)).src as *mut SuspendingSource;
        if (*src).served >= (*src).limit {
            return 0;
        }
        (*src).pub_mgr.next_input_byte = (*src).data.as_ptr().add((*src).served);
        (*src).pub_mgr.bytes_in_buffer = (*src).limit - (*src).served;
        (*src).served = (*src).limit;
    }
    1
}

unsafe extern "C" fn skip_within_limit(cinfo: *mut c_void, num_bytes: c_long) {
    if num_bytes <= 0 {
        return;
    }
    // SAFETY: as in `fill_until_limit`.
    unsafe {
        let src: *mut SuspendingSource =
            (*(cinfo as *mut JpegDecompressPublic)).src as *mut SuspendingSource;
        let in_buffer: usize = (*src).pub_mgr.bytes_in_buffer;
        let step: usize = (num_bytes as usize).min(in_buffer);
        (*src).pub_mgr.next_input_byte = (*src).pub_mgr.next_input_byte.add(step);
        (*src).pub_mgr.bytes_in_buffer = in_buffer - step;
        (*src).served = ((*src).served + num_bytes as usize - step).min((*src).limit);
    }
}

unsafe extern "C" fn source_noop(_cinfo: *mut c_void) {}

/// Offset just past the first SOS segment: a complete header, no body.
fn first_sos_end(jpeg: &[u8]) -> usize {
    let sos: usize = jpeg
        .windows(2)
        .position(|w| w == [0xFF, 0xDA])
        .expect("an SOS marker");
    sos + 2 + usize::from(u16::from_be_bytes([jpeg[sos + 2], jpeg[sos + 3]]))
}

/// The buffered-image start with the body still arriving (P4-13) publishes
/// the output dimensions and returns before any decode. It used to return
/// there before the high-precision check, so the request was accepted with a
/// row the reads cannot deliver. Upstream's master selection refuses it inside
/// `jpeg_start_decompress`, before that early return (`jdapistd.c`).
#[test]
fn twelve_bit_buffered_start_with_the_body_still_arriving_refuses_the_request() {
    clear_error();
    let mut err: Box<JpegErrorMgr> = Box::new(unsafe { std::mem::zeroed() });
    let mut cinfo: Box<JpegDecompressPublic> = Box::new(unsafe { std::mem::zeroed() });
    let mut source: Box<SuspendingSource> = Box::new(SuspendingSource {
        // SAFETY: a plain `#[repr(C)]` struct of pointers, a size and
        // `Option<fn>`s, for which all-zero is NULL / `None`.
        pub_mgr: unsafe { std::mem::zeroed() },
        data: MONKEY12,
        served: 0,
        limit: first_sos_end(MONKEY12),
    });
    source.pub_mgr.init_source = Some(source_noop);
    source.pub_mgr.fill_input_buffer = Some(fill_until_limit);
    source.pub_mgr.skip_input_data = Some(skip_within_limit);
    source.pub_mgr.term_source = Some(source_noop);
    // SAFETY: every pointer refers to a box owned here that outlives the
    // decompressor, destroyed at the end.
    unsafe {
        let errp: *mut JpegErrorMgr = jpeg_std_error(&mut *err);
        (*errp).error_exit = Some(recording_error_exit);
        cinfo.err = errp;
        let p: *mut c_void = &mut *cinfo as *mut JpegDecompressPublic as *mut c_void;
        jpeg_CreateDecompress(p, 80, std::mem::size_of::<JpegDecompressPublic>());
        cinfo.src = &mut source.pub_mgr as *mut JpegSourceMgr;
        assert_eq!(jpeg_read_header(p, 1), JPEG_HEADER_OK);
        assert_eq!(take_error(), None);
        cinfo.buffered_image = 1;
        cinfo.out_color_space = JCS_GRAYSCALE;
        assert_eq!(jpeg_start_decompress(p), 0);
        assert_eq!(
            take_error(),
            Some((
                JERR_CONVERSION_NOTIMPL,
                "Unsupported color conversion request".to_string()
            ))
        );
        assert_eq!(cinfo.global_state, DSTATE_READY);
        jpeg_destroy_decompress(p);
    }
}

/// A 16×16 grayscale 12-bit stream, narrower and with fewer components than
/// `monkey12.jpg`, so a row of the previous image cannot fit one of its rows.
fn small_gray_12bit() -> &'static [u8] {
    let samples: Vec<i16> = (0..16 * 16).map(|i| ((i * 97) % 4096) as i16).collect();
    Box::leak(
        libjpeg_turbo_rs::precision::compress_12bit(
            &samples,
            16,
            16,
            1,
            90,
            libjpeg_turbo_rs::Subsampling::S444,
        )
        .expect("12-bit grayscale fixture")
        .into_boxed_slice(),
    )
}

/// Decode `monkey12.jpg` partly or wholly, end that decode with `end_first`,
/// then decode a second image on the same handle and require *its* samples.
fn assert_reuse_decodes_the_second_image(
    rows_of_first: u32,
    end_first: unsafe extern "C" fn(*mut c_void) -> c_int,
    what: &str,
) {
    let gray: &'static [u8] = small_gray_12bit();
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    assert_eq!(dec.start(), 1);
    for _ in 0..rows_of_first {
        let mut row: GuardedRow<i16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_12);
        assert_eq!(dec.read12(&mut row), 1);
    }
    // SAFETY: a started decompressor; `gray` is `'static`.
    unsafe {
        end_first(dec.ptr());
        jpeg_mem_src(dec.ptr(), gray.as_ptr(), gray.len() as c_ulong);
        assert_eq!(jpeg_read_header(dec.ptr(), 1), JPEG_HEADER_OK);
    }
    assert_eq!(take_error(), None, "{what}: ending the first decode");
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    assert_eq!(
        (
            dec.cinfo.output_width,
            dec.cinfo.output_height,
            dec.cinfo.output_components
        ),
        (16, 16, 1)
    );
    let second: Vec<i16> = read_all_12(&mut dec);
    let native: libjpeg_turbo_rs::precision::Image12 =
        libjpeg_turbo_rs::precision::decompress_12bit(gray).expect("native 12-bit decode");
    assert_eq!(
        second, native.data,
        "{what}: the second image, not the first"
    );
}

unsafe extern "C" fn abort_returning(cinfo: *mut c_void) -> c_int {
    // SAFETY: forwarded from the caller's contract.
    unsafe { jpeg_abort_decompress(cinfo) };
    1
}

/// The lazily decoded 12-bit state outlived the decode that made it. After an
/// abort part-way through, the second image's reads were served the first
/// image's remaining 149 × 3-sample rows, into rows sized 16 × 1.
#[test]
fn twelve_bit_reuse_after_abort_decodes_the_new_image() {
    assert_reuse_decodes_the_second_image(1, abort_returning, "abort after one row");
}

/// The same stale state after a complete decode and `jpeg_finish_decompress`:
/// the exhausted cursor made the second image read as already at EOF.
#[test]
fn twelve_bit_reuse_after_finish_decodes_the_new_image() {
    assert_reuse_decodes_the_second_image(227, jpeg_finish_decompress, "finish after every row");
}

// ---------------------------------------------------------------------------
// Positive controls: the default request still decodes, rows flush against
// the guard, pixel-identical to stock djpeg where djpeg can write the format.
// ---------------------------------------------------------------------------

/// Stock `djpeg` able to decode `jpeg` with `args`, or `None` when no C tool
/// with high-precision support is installed (the one allowed skip). With
/// `LIBJPEG_TURBO_PREFIX` set an oracle is provisioned, so a miss is fatal.
fn djpeg_with(args: &[&str], jpeg: &[u8], label: &str) -> Option<std::process::Output> {
    let required: bool = std::env::var_os("LIBJPEG_TURBO_PREFIX").is_some();
    let Some(djpeg) = oracle_prefix::c_tool_path("djpeg") else {
        assert!(!required, "LIBJPEG_TURBO_PREFIX is set but has no djpeg");
        eprintln!("SKIP {label}: djpeg not found");
        return None;
    };
    let dir: tempfile::TempDir = tempfile::tempdir().expect("tempdir");
    let input: PathBuf = dir.path().join("in.jpg");
    std::fs::write(&input, jpeg).expect("write input");
    // A djpeg older than 3.0 has no 12/16-bit support; that is a missing tool.
    let probe: std::process::Output = run(&djpeg, &[], &input);
    if !probe.status.success() {
        assert!(
            !required,
            "provisioned djpeg cannot decode the {label} fixture: {}",
            String::from_utf8_lossy(&probe.stderr)
        );
        eprintln!(
            "SKIP {label}: {} lacks high-precision support",
            djpeg.display()
        );
        return None;
    }
    Some(run(&djpeg, args, &input))
}

fn run(djpeg: &Path, args: &[&str], input: &Path) -> std::process::Output {
    Command::new(djpeg)
        .args(args)
        .arg(input)
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", djpeg.display()))
}

/// `(width, height, channels, samples)` of a 16-bit-per-sample PNM.
fn parse_wide_pnm(pnm: &[u8]) -> (usize, usize, usize, Vec<u16>) {
    let mut fields: Vec<usize> = Vec::new();
    let mut pos: usize = 2;
    let channels: usize = match &pnm[..2] {
        b"P5" => 1,
        b"P6" => 3,
        other => panic!("not a binary PNM: {other:?}"),
    };
    while fields.len() < 3 {
        while pnm[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let start: usize = pos;
        while pnm[pos].is_ascii_digit() {
            pos += 1;
        }
        fields.push(
            std::str::from_utf8(&pnm[start..pos])
                .unwrap()
                .parse()
                .unwrap(),
        );
    }
    pos += 1; // the single whitespace after maxval
    assert!(fields[2] > 255, "expected two bytes a sample");
    let samples: Vec<u16> = pnm[pos..]
        .chunks_exact(2)
        .map(|pair| u16::from_be_bytes([pair[0], pair[1]]))
        .collect();
    assert_eq!(samples.len(), fields[0] * fields[1] * channels);
    (fields[0], fields[1], channels, samples)
}

/// Every row of the default request, each read into its own guarded row.
fn read_all_12(dec: &mut Decompressor) -> Vec<i16> {
    let mut image: Vec<i16> = Vec::new();
    for y in 0..dec.cinfo.output_height {
        let mut row: GuardedRow<i16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_12);
        assert_eq!(dec.read12(&mut row), 1, "row {y}");
        assert_eq!(take_error(), None, "row {y}");
        row.assert_surroundings_intact("12-bit default request");
        image.extend(row.samples());
    }
    image
}

#[test]
fn twelve_bit_default_request_matches_djpeg_flush_against_the_guard() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    assert_eq!(
        (dec.cinfo.out_color_space, dec.cinfo.output_components),
        (JCS_RGB, 3)
    );
    let image: Vec<i16> = read_all_12(&mut dec);
    let Some(out) = djpeg_with(&["-pnm"], MONKEY12, "monkey12") else {
        return;
    };
    assert!(out.status.success(), "djpeg monkey12.jpg");
    let (width, height, channels, expected) = parse_wide_pnm(&out.stdout);
    assert_eq!(
        (width, height, channels),
        (
            dec.cinfo.output_width as usize,
            dec.cinfo.output_height as usize,
            3
        )
    );
    let actual: Vec<u16> = image.iter().map(|&s| s as u16).collect();
    let differing: usize = actual.iter().zip(&expected).filter(|(a, e)| a != e).count();
    assert_eq!(differing, 0, "samples differing from djpeg");
}

/// A four-component default request (CMYK) still decodes, with stock's rows.
/// djpeg writes no four-component format, so the reference is the stock
/// library's own output for this file ([`cmyk12_stock_rows`]).
#[test]
fn twelve_bit_cmyk_default_request_decodes_flush_against_the_guard() {
    let mut dec: Decompressor = Decompressor::new(CMYK12);
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    assert_eq!(
        (dec.cinfo.out_color_space, dec.cinfo.output_components),
        (JCS_CMYK, 4)
    );
    let image: Vec<i16> = read_all_12(&mut dec);
    assert_eq!(image, cmyk12_stock_rows());
}

/// `JCS_EXT_RGB` is `JCS_RGB`'s layout under another name: the native decode is
/// already that row, and stock honours the request with the same samples.
#[test]
fn twelve_bit_ext_rgb_request_is_the_rgb_row() {
    let mut dec: Decompressor = Decompressor::new(MONKEY12);
    dec.cinfo.out_color_space = JCS_EXT_RGB;
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    assert_eq!(dec.cinfo.output_components, 3);
    let image: Vec<i16> = read_all_12(&mut dec);
    let Some(out) = djpeg_with(&["-pnm"], MONKEY12, "monkey12") else {
        return;
    };
    assert!(out.status.success(), "djpeg monkey12.jpg");
    let (_, _, _, expected) = parse_wide_pnm(&out.stdout);
    let actual: Vec<u16> = image.iter().map(|&s| s as u16).collect();
    assert_eq!(actual, expected, "the RGB samples djpeg writes");
}

// ---------------------------------------------------------------------------
// 16-bit lossless: the same copy, and here libjpeg's own answers are known.
// ---------------------------------------------------------------------------

/// Lossless output allows no lossy colour conversion: stock refuses
/// `-grayscale` from this RGB frame with `JERR_CONVERSION_NOTIMPL`. Before the fix the shim wrote 24 × 3 samples
/// into the 24-sample row.
#[test]
fn sixteen_bit_lossless_grayscale_is_refused_like_libjpeg() {
    let mut dec: Decompressor = Decompressor::new(RGB16);
    dec.cinfo.out_color_space = JCS_GRAYSCALE;
    assert_refused_16(
        &mut dec,
        JERR_CONVERSION_NOTIMPL,
        "Unsupported color conversion request",
        "16-bit JCS_GRAYSCALE from RGB",
    );
    if let Some(out) = djpeg_with(&["-grayscale"], RGB16, "rgb16") {
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("Unsupported color conversion request"),
            "djpeg: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// libjpeg quantizes only 8- and 12-bit samples; anything else is
/// `JERR_BAD_PRECISION` with the precision as the parameter.
#[test]
fn sixteen_bit_lossless_quantization_is_refused_like_libjpeg() {
    let mut dec: Decompressor = Decompressor::new(RGB16);
    dec.cinfo.quantize_colors = 1;
    assert_refused_16(
        &mut dec,
        JERR_BAD_PRECISION,
        "Unsupported JPEG data precision 16",
        "16-bit quantize_colors",
    );
    if let Some(out) = djpeg_with(&["-colors", "16"], RGB16, "rgb16") {
        assert!(!out.status.success());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("Unsupported JPEG data precision 16"),
            "djpeg: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Lossless output is never scaled (`jdmaster.c` hardwires "no scaling" for
/// it), so `scale 1/2` publishes — and decodes — the full 24-pixel row.
/// Before the fix `jpeg_calc_output_dimensions` published 12.
#[test]
fn sixteen_bit_lossless_ignores_scaling_like_libjpeg() {
    let mut dec: Decompressor = Decompressor::new(RGB16);
    dec.cinfo.scale_num = 1;
    dec.cinfo.scale_denom = 2;
    dec.calc_output_dimensions();
    assert_eq!((dec.cinfo.output_width, dec.cinfo.output_height), (24, 16));
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    let mut image: Vec<u16> = Vec::new();
    for y in 0..dec.cinfo.output_height {
        let mut row: GuardedRow<u16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_16);
        assert_eq!(dec.read16(&mut row), 1, "row {y}");
        assert_eq!(take_error(), None, "row {y}");
        row.assert_surroundings_intact("16-bit scale 1/2");
        image.extend(row.samples());
    }
    let Some(out) = djpeg_with(&["-scale", "1/2", "-pnm"], RGB16, "rgb16") else {
        return;
    };
    assert!(out.status.success(), "djpeg -scale 1/2");
    let (width, height, channels, expected) = parse_wide_pnm(&out.stdout);
    assert_eq!((width, height, channels), (24, 16, 3));
    assert_eq!(image, expected, "pixel-identical to djpeg");
}

/// The 16-bit counterpart of
/// `twelve_bit_rows_republished_after_start_are_never_overrun`.
#[test]
fn sixteen_bit_rows_republished_after_start_are_never_overrun() {
    let mut dec: Decompressor = Decompressor::new(RGB16);
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    dec.cinfo.out_color_space = JCS_GRAYSCALE;
    dec.assert_calc_refused_after_start();
    assert_eq!(dec.cinfo.output_components, 3);
    // Lossless output has no scale to narrow it with, so the application
    // writes the field itself.
    dec.cinfo.output_components = 1;
    assert_read_refused_16(
        &mut dec,
        JERR_BUFFER_SIZE,
        "Buffer passed to JPEG library is too small",
        "16-bit row republished as grayscale after start",
    );
}

/// Besides the default, lossless output accepts a null conversion
/// (`out_color_space == jpeg_color_space`, `jdcolor.c`'s default arm), which
/// delivers the stored samples — exactly what the native 16-bit decode
/// returns. Here the caller declares their colour space unknown, as libjpeg
/// lets it; stock's default output for this RGB frame is the same samples.
#[test]
fn sixteen_bit_lossless_null_conversion_returns_the_stored_samples() {
    let mut dec: Decompressor = Decompressor::new(RGB16);
    dec.cinfo.jpeg_color_space = JCS_UNKNOWN;
    dec.cinfo.out_color_space = JCS_UNKNOWN;
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    assert_eq!(dec.cinfo.output_components, 3);
    let mut image: Vec<u16> = Vec::new();
    for y in 0..dec.cinfo.output_height {
        let mut row: GuardedRow<u16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_16);
        assert_eq!(dec.read16(&mut row), 1, "row {y}");
        assert_eq!(take_error(), None, "row {y}");
        row.assert_surroundings_intact("16-bit null conversion");
        image.extend(row.samples());
    }
    let Some(out) = djpeg_with(&["-pnm"], RGB16, "rgb16") else {
        return;
    };
    assert!(out.status.success(), "djpeg rgb16");
    let (width, height, channels, expected) = parse_wide_pnm(&out.stdout);
    assert_eq!((width, height, channels), (24, 16, 3));
    assert_eq!(image, expected, "the stored samples djpeg writes");
}

/// The header labels every 3-component frame YCbCr (P4-99), so `JCS_YCbCr`
/// looks like a null conversion here. It is not one for this RGB-coded frame,
/// and stock refuses it (`jdcolor.c`: lossless output allows no lossy colour
/// conversion); the shim refuses it too rather than hand back RGB samples.
#[test]
fn sixteen_bit_lossless_ycbcr_from_an_rgb_frame_is_refused() {
    let mut dec: Decompressor = Decompressor::new(RGB16);
    dec.cinfo.out_color_space = JCS_YCBCR;
    assert_refused_16(
        &mut dec,
        JERR_CONVERSION_NOTIMPL,
        "Unsupported color conversion request",
        "16-bit JCS_YCbCr from RGB",
    );
}

/// Master selection switches raw-data output and scaling off for lossless
/// frames (`jdmaster.c` `master_selection`), so the start serves scanlines.
/// The shim used to keep `raw_data_out`, leave `DSTATE_RAW_OK` and refuse
/// every scanline read.
#[test]
fn sixteen_bit_lossless_raw_data_request_still_serves_scanlines_like_libjpeg() {
    let mut dec: Decompressor = Decompressor::new(RGB16);
    dec.cinfo.raw_data_out = 1;
    dec.cinfo.scale_num = 1;
    dec.cinfo.scale_denom = 2;
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    assert_eq!(dec.cinfo.raw_data_out, 0, "raw_data_out is switched off");
    assert_eq!((dec.cinfo.scale_num, dec.cinfo.scale_denom), (1, 1));
    let mut image: Vec<u16> = Vec::new();
    for y in 0..dec.cinfo.output_height {
        let mut row: GuardedRow<u16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_16);
        assert_eq!(dec.read16(&mut row), 1, "row {y}");
        assert_eq!(take_error(), None, "row {y}");
        row.assert_surroundings_intact("16-bit raw_data_out request");
        image.extend(row.samples());
    }
    let Some(out) = djpeg_with(&["-pnm"], RGB16, "rgb16") else {
        return;
    };
    assert!(out.status.success(), "djpeg rgb16");
    let (width, height, channels, expected) = parse_wide_pnm(&out.stdout);
    assert_eq!((width, height, channels), (24, 16, 3));
    assert_eq!(image, expected, "pixel-identical to djpeg");
}

/// The samples `p4_267_cmyk16_lossless_20x10.jpg` was encoded from. The frame
/// is lossless, so a decode of its stored samples must return exactly these.
fn cmyk16_gradient() -> Vec<u16> {
    let (width, height): (usize, usize) = (20, 10);
    let mut samples: Vec<u16> = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        for x in 0..width {
            for c in 0..4 {
                samples.push(((x * 3001 + y * 7919 + c * 12345) & 0xFFFF) as u16);
            }
        }
    }
    samples
}

/// `jpeg` with the transform byte of the Adobe APP14 marker right after SOI
/// set to `transform`: the same stored samples, which libjpeg classifies as
/// another colour space (`jdapimin.c` `default_decompress_parms`: 1 is YCbCr
/// for three components, 2 is YCCK for four).
fn with_adobe_transform(jpeg: &[u8], transform: u8) -> &'static [u8] {
    assert_eq!(
        jpeg[2..4],
        [0xFF, 0xEE],
        "an Adobe APP14 marker follows SOI"
    );
    assert_eq!(&jpeg[6..11], b"Adobe");
    let length: usize = u16::from_be_bytes([jpeg[4], jpeg[5]]) as usize;
    let transform_at: usize = 4 + length - 1;
    assert_eq!(jpeg[transform_at], 0, "the fixture stores transform 0");
    let mut twin: Vec<u8> = jpeg.to_vec();
    twin[transform_at] = transform;
    twin.leak()
}

/// Every row of the started request, each read into its own guarded row.
fn read_all_16(dec: &mut Decompressor, what: &str) -> Vec<u16> {
    let mut image: Vec<u16> = Vec::new();
    for y in 0..dec.cinfo.output_height {
        let mut row: GuardedRow<u16> = GuardedRow::new(dec.published_row_samples(), SENTINEL_16);
        assert_eq!(dec.read16(&mut row), 1, "{what}: row {y}");
        assert_eq!(take_error(), None, "{what}: row {y}");
        row.assert_surroundings_intact(what);
        image.extend(row.samples());
    }
    image
}

/// A YCbCr-coded lossless frame asked for `JCS_YCbCr` is upstream's null
/// conversion (`jdcolor.c`), and stock libjpeg-turbo 3.2.0 serves its stored
/// samples (checked with a statically linked stock probe). The first P4-267
/// fix refused it with `JERR_CONVERSION_NOTIMPL`, which `main` did not: the
/// header labels every 3-component frame YCbCr (P4-99), so it could not tell
/// this frame from the RGB-coded one, which must be refused. The shim now
/// compares against the frame's classified colour space instead (codex review).
#[test]
fn sixteen_bit_lossless_ycbcr_frame_serves_its_stored_samples_like_libjpeg() {
    let mut dec: Decompressor = Decompressor::new(with_adobe_transform(RGB16, 1));
    dec.cinfo.out_color_space = JCS_YCBCR;
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    assert_eq!(dec.cinfo.output_components, 3);
    let image: Vec<u16> = read_all_16(&mut dec, "16-bit JCS_YCbCr from a YCbCr frame");
    // The frame differs from RGB16 only in the transform byte, so its stored
    // samples are RGB16's, which djpeg writes for RGB16's default request.
    let Some(out) = djpeg_with(&["-pnm"], RGB16, "rgb16") else {
        return;
    };
    assert!(out.status.success(), "djpeg rgb16");
    let (width, height, channels, expected) = parse_wide_pnm(&out.stdout);
    assert_eq!((width, height, channels), (24, 16, 3));
    assert_eq!(image, expected, "the stored samples");
}

/// The 4-component member of the same class: the header labels every
/// 4-component frame CMYK, and stock serves a YCCK-coded lossless frame's
/// stored samples for `JCS_YCCK`. djpeg writes no four-component output, so the
/// oracle is the gradient stock libjpeg-turbo encoded losslessly; the stock
/// probe returned exactly it for this request.
#[test]
fn sixteen_bit_lossless_ycck_frame_serves_its_stored_samples_like_libjpeg() {
    let mut dec: Decompressor = Decompressor::new(with_adobe_transform(CMYK16, 2));
    dec.cinfo.out_color_space = JCS_YCCK;
    assert_eq!(dec.start(), 1);
    assert_eq!(take_error(), None);
    assert_eq!(dec.cinfo.output_components, 4);
    let image: Vec<u16> = read_all_16(&mut dec, "16-bit JCS_YCCK from a YCCK frame");
    assert_eq!(image, cmyk16_gradient(), "the stored samples");
}

/// The 4-component mirror of the RGB-frame refusal: lossless output allows no
/// colour conversion, and stock refuses `JCS_YCCK` from a CMYK-coded frame.
#[test]
fn sixteen_bit_lossless_ycck_from_a_cmyk_frame_is_refused() {
    let mut dec: Decompressor = Decompressor::new(CMYK16);
    dec.cinfo.out_color_space = JCS_YCCK;
    assert_refused_16(
        &mut dec,
        JERR_CONVERSION_NOTIMPL,
        "Unsupported color conversion request",
        "16-bit JCS_YCCK from CMYK",
    );
}

/// Issue #751 (P4-312): a caller-declared null conversion on lossy 12-bit
/// data. With `jpeg_color_space` and `out_color_space` both `JCS_UNKNOWN`,
/// stock takes `jdcolor.c`'s default arm, `null_convert`: the stored samples.
/// For CMYK-coded data its `JCS_CMYK` request is the same `null_convert`, so
/// stock returns the same rows for both, which [`cmyk12_stock_rows`] records.
/// capi 0.3.0 served this request; P4-267's refusal now rejects it at start.
#[test]
#[ignore = "#751 (P4-312): 12-bit start refuses a declared null conversion that capi 0.3.0 served"]
fn twelve_bit_null_conversion_on_a_cmyk_frame_serves_the_stored_samples() {
    let mut dec: Decompressor = Decompressor::new(CMYK12);
    dec.cinfo.jpeg_color_space = JCS_UNKNOWN;
    dec.cinfo.out_color_space = JCS_UNKNOWN;
    assert_eq!(dec.start(), 1);
    assert_eq!(
        take_error(),
        None,
        "stock honours a declared null conversion"
    );
    assert_eq!(
        (dec.cinfo.out_color_space, dec.cinfo.output_components),
        (JCS_UNKNOWN, 4)
    );
    // Every row into its own guarded row, with the canaries checked.
    let image: Vec<i16> = read_all_12(&mut dec);
    assert_eq!(image, cmyk12_stock_rows());
}

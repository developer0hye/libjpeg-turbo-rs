//! FFI A1-11: classic libjpeg (`jpeg_*`) decode entry points.
//!
//! This module exposes the libjpeg-compatible C API used by applications
//! such as `djpeg`, Pillow, ImageMagick, and countless others. Unlike the
//! TurboJPEG 3 (`tj3*`) surface in `tj3.rs`, these functions take a
//! caller-allocated `struct jpeg_decompress_struct` and cooperate with
//! caller-allocated `struct jpeg_error_mgr` / source manager sub-structs.
//!
//! `JpegDecompressPublic` is a **byte-exact ABI mirror** of libjpeg's
//! `struct jpeg_decompress_struct` as declared in
//! `references/libjpeg-turbo/src/jpeglib.h` for `JPEG_LIB_VERSION = 80`.
//! Every field appears in the correct order with the correct type size
//! and alignment so real libjpeg callers (stock `djpeg`, Pillow,
//! ImageMagick, etc.) can read any documented field at the right offset
//! — notably `data_precision`, `jpeg_color_space`, `output_width`,
//! `comp_info`, and the quantization/Huffman table pointer arrays.
//!
//! Because the struct has no room for Rust-owned state (adding a
//! trailing field would overflow the caller's
//! `sizeof(struct jpeg_decompress_struct)` allocation), the private
//! Rust-side state hangs off the opaque `master` slot upstream reserves for
//! its own per-instance state, and is freed in `jpeg_destroy_decompress`.

use std::ffi::{c_int, c_long, c_short, c_uint, c_void, CString};

use libjpeg_turbo_rs::PixelFormat;

use crate::alloc::libc_from_slice;
use crate::memmgr;

/// libjpeg `boolean` typedef is `int` in the upstream header. All callers
/// use `TRUE` = 1 / `FALSE` = 0.
type CBoolean = c_int;

/// libjpeg `JDIMENSION` typedef.
type JDimension = u32;

/// Exact copy of libjpeg's `jpeg_read_header` return codes. Matches
/// `jpeglib.h`:
/// - `JPEG_SUSPENDED = 0`
/// - `JPEG_HEADER_OK = 1`
/// - `JPEG_HEADER_TABLES_ONLY = 2`
pub const JPEG_SUSPENDED: c_int = 0;
pub const JPEG_HEADER_OK: c_int = 1;
pub const JPEG_HEADER_TABLES_ONLY: c_int = 2;

/// Maximum message length recorded by the default error manager.
#[allow(dead_code)]
const JMSG_LENGTH_MAX: usize = 200;
/// Maximum string-parameter length for error messages.
const JMSG_STR_PARM_MAX: usize = 80;

// ---------------------------------------------------------------------------
// `struct jpeg_error_mgr` — minimal ABI-compatible layout.
// ---------------------------------------------------------------------------
//
// Real libjpeg's `jpeg_error_mgr` has ~15 fields totalling ~400 bytes. We
// expose enough of the layout that:
//   (a) `jpeg_std_error(err)` can populate the callbacks, and
//   (b) clients can write `cinfo.err = jpeg_std_error(&err);` to hook the
//       manager into a decompress struct (which requires `err` to be the
//       first field of `jpeg_decompress_struct`).
//
// Callers that walk uninitialised fields past what we expose here invoke
// undefined behavior in real libjpeg too, so the minimal layout is a
// safe starting point for a drop-in shim.

/// Public-facing layout of `struct jpeg_error_mgr`. `#[repr(C)]` pins the
/// field order; `MaybeUninit` slots hold the (unused) buffers required
/// by the real libjpeg `format_message` contract.
#[repr(C)]
pub struct JpegErrorMgr {
    pub error_exit: Option<unsafe extern "C" fn(*mut c_void)>,
    pub emit_message: Option<unsafe extern "C" fn(*mut c_void, c_int)>,
    pub output_message: Option<unsafe extern "C" fn(*mut c_void)>,
    pub format_message: Option<unsafe extern "C" fn(*mut c_void, *mut u8)>,
    pub reset_error_mgr: Option<unsafe extern "C" fn(*mut c_void)>,
    pub msg_code: c_int,
    /// Union in the C header. We reserve the larger branch (char[80]).
    pub msg_parm: [u8; JMSG_STR_PARM_MAX],
    pub trace_level: c_int,
    pub num_warnings: c_long,
    pub jpeg_message_table: *const *const u8,
    pub last_jpeg_message: c_int,
    pub addon_message_table: *const *const u8,
    pub first_addon_message: c_int,
    pub last_addon_message: c_int,
}

// ---------------------------------------------------------------------------
// `struct jpeg_source_mgr` — verbatim layout.
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct JpegSourceMgr {
    pub next_input_byte: *const u8,
    pub bytes_in_buffer: usize,
    pub init_source: Option<unsafe extern "C" fn(*mut c_void)>,
    pub fill_input_buffer: Option<unsafe extern "C" fn(*mut c_void) -> CBoolean>,
    pub skip_input_data: Option<unsafe extern "C" fn(*mut c_void, c_long)>,
    pub resync_to_restart: Option<unsafe extern "C" fn(*mut c_void, c_int) -> CBoolean>,
    pub term_source: Option<unsafe extern "C" fn(*mut c_void)>,
}

// ---------------------------------------------------------------------------
// JPEG sub-structs referenced from `jpeg_decompress_struct`.
// ---------------------------------------------------------------------------
//
// Each struct below is a byte-exact mirror of the corresponding
// `typedef struct { … }` in `references/libjpeg-turbo/src/jpeglib.h`.
// Real libjpeg callers read these fields via pointer indirection from
// `cinfo.quant_tbl_ptrs[i]`, `cinfo.dc_huff_tbl_ptrs[i]`,
// `cinfo.comp_info`, and `cinfo.marker_list`, so the layout must match
// the C header exactly.

/// Width/height limits per the JPEG standard. Mirrors the numeric
/// constants in `jpeglib.h`.
const DCTSIZE2: usize = 64;
const NUM_QUANT_TBLS: usize = 4;
const NUM_HUFF_TBLS: usize = 4;
const NUM_ARITH_TBLS: usize = 16;
const MAX_COMPS_IN_SCAN: usize = 4;
const C_MAX_BLOCKS_IN_MCU: c_int = 10;
const D_MAX_BLOCKS_IN_MCU: usize = 10;
const MAX_SAMP_FACTOR: c_int = 4;

/// `JQUANT_TBL` from `jpeglib.h`. 64 `UINT16` quant values + a
/// `boolean sent_table` flag. Total size: 132 bytes on most targets.
#[repr(C)]
pub struct JQuantTblPublic {
    pub quantval: [u16; DCTSIZE2],
    pub sent_table: CBoolean,
}

/// `JHUFF_TBL` from `jpeglib.h`: `UINT8 bits[17]`, `UINT8 huffval[256]` and
/// `boolean sent_table`. Total size: 280 bytes (273, padded to 276 for the
/// `int` flag, plus the flag).
#[repr(C)]
pub struct JHuffTblPublic {
    pub bits: [u8; 17],
    pub huffval: [u8; 256],
    pub sent_table: CBoolean,
}

/// `jpeg_component_info` from `jpeglib.h`. The encode-side shim
/// (`JpegComponentInfoCompress`) is a distinct type used only by
/// `jpeg_compress_struct`; this one mirrors the full decode-side
/// layout.
#[repr(C)]
pub struct JpegComponentInfoPublic {
    pub component_id: c_int,
    pub component_index: c_int,
    pub h_samp_factor: c_int,
    pub v_samp_factor: c_int,
    pub quant_tbl_no: c_int,
    pub dc_tbl_no: c_int,
    pub ac_tbl_no: c_int,
    pub width_in_blocks: JDimension,
    pub height_in_blocks: JDimension,
    /// `DCT_h_scaled_size` under `JPEG_LIB_VERSION >= 70`.
    pub dct_h_scaled_size: c_int,
    /// `DCT_v_scaled_size` under `JPEG_LIB_VERSION >= 70`.
    pub dct_v_scaled_size: c_int,
    pub downsampled_width: JDimension,
    pub downsampled_height: JDimension,
    pub component_needed: CBoolean,
    pub mcu_width: c_int,
    pub mcu_height: c_int,
    pub mcu_blocks: c_int,
    pub mcu_sample_width: c_int,
    pub last_col_width: c_int,
    pub last_row_height: c_int,
    pub quant_table: *mut JQuantTblPublic,
    pub dct_table: *mut c_void,
}

/// `struct jpeg_marker_struct` from `jpeglib.h`.
#[repr(C)]
pub struct JpegMarkerStructPublic {
    pub next: *mut JpegMarkerStructPublic,
    pub marker: u8,
    pub original_length: c_uint,
    pub data_length: c_uint,
    pub data: *mut u8,
}

// ---------------------------------------------------------------------------
// `struct jpeg_decompress_struct` — full ABI mirror.
// ---------------------------------------------------------------------------
//
// Matches libjpeg-turbo's `struct jpeg_decompress_struct` declared in
// `references/libjpeg-turbo/src/jpeglib.h` (lines ~523–770) for
// `JPEG_LIB_VERSION = 80`. Field order, type sizes, and alignment are
// byte-exact so that real libjpeg consumers can read any documented
// field at its standard offset — most importantly `data_precision`
// (historically at offset ~524 on LP64 targets), which stock `djpeg`
// validates before producing output.
//
// Private Rust-side state (`DecompressPrivate`) is boxed behind the opaque
// `master` field; see `decompress_private_raw`.

/// Byte-exact ABI mirror of libjpeg's `struct jpeg_decompress_struct`.
#[repr(C)]
pub struct JpegDecompressPublic {
    // --- jpeg_common_fields (shared with jpeg_compress_struct) ------------
    pub err: *mut JpegErrorMgr,
    pub mem: *mut c_void,
    pub progress: *mut c_void,
    pub client_data: *mut c_void,
    pub is_decompressor: CBoolean,
    pub global_state: c_int,

    // --- decompressor-specific: source manager ----------------------------
    pub src: *mut JpegSourceMgr,

    // --- basic image description, filled by jpeg_read_header() ------------
    pub image_width: JDimension,
    pub image_height: JDimension,
    pub num_components: c_int,
    pub jpeg_color_space: c_int,

    // --- decompression processing parameters ------------------------------
    pub out_color_space: c_int,
    pub scale_num: c_uint,
    pub scale_denom: c_uint,
    pub output_gamma: f64,
    pub buffered_image: CBoolean,
    pub raw_data_out: CBoolean,
    pub dct_method: c_int,
    pub do_fancy_upsampling: CBoolean,
    pub do_block_smoothing: CBoolean,
    pub quantize_colors: CBoolean,
    pub dither_mode: c_int,
    pub two_pass_quantize: CBoolean,
    pub desired_number_of_colors: c_int,
    pub enable_1pass_quant: CBoolean,
    pub enable_external_quant: CBoolean,
    pub enable_2pass_quant: CBoolean,

    // --- description of the actual output image (set by start_decompress) -
    pub output_width: JDimension,
    pub output_height: JDimension,
    pub out_color_components: c_int,
    pub output_components: c_int,
    pub rec_outbuf_height: c_int,

    pub actual_number_of_colors: c_int,
    /// `JSAMPARRAY colormap` — pointer to a 2-D `JSAMPLE *` array.
    pub colormap: *mut *mut u8,

    // --- state variables --------------------------------------------------
    pub output_scanline: JDimension,
    pub input_scan_number: c_int,
    pub input_iMCU_row: JDimension,
    pub output_scan_number: c_int,
    pub output_iMCU_row: JDimension,

    /// `int (*coef_bits)[DCTSIZE2]` — points to an array of
    /// `num_components` coef-bit arrays. We expose the pointer only.
    pub coef_bits: *mut [c_int; DCTSIZE2],

    // --- internal JPEG parameters: quant/Huffman table pointer arrays ----
    pub quant_tbl_ptrs: [*mut JQuantTblPublic; NUM_QUANT_TBLS],
    pub dc_huff_tbl_ptrs: [*mut JHuffTblPublic; NUM_HUFF_TBLS],
    pub ac_huff_tbl_ptrs: [*mut JHuffTblPublic; NUM_HUFF_TBLS],

    // --- these fields are never carried across datastreams ----------------
    pub data_precision: c_int,
    pub comp_info: *mut JpegComponentInfoPublic,
    /// `is_baseline` is present only under `JPEG_LIB_VERSION >= 80`.
    pub is_baseline: CBoolean,
    pub progressive_mode: CBoolean,
    pub arith_code: CBoolean,

    pub arith_dc_L: [u8; NUM_ARITH_TBLS],
    pub arith_dc_U: [u8; NUM_ARITH_TBLS],
    pub arith_ac_K: [u8; NUM_ARITH_TBLS],

    pub restart_interval: c_uint,

    // --- optional markers (JFIF, Adobe, plus raw marker list) --------------
    pub saw_JFIF_marker: CBoolean,
    pub JFIF_major_version: u8,
    pub JFIF_minor_version: u8,
    pub density_unit: u8,
    pub X_density: u16,
    pub Y_density: u16,
    pub saw_Adobe_marker: CBoolean,
    pub Adobe_transform: u8,

    pub CCIR601_sampling: CBoolean,

    pub marker_list: *mut JpegMarkerStructPublic,

    // --- fields computed during decompression startup ---------------------
    pub max_h_samp_factor: c_int,
    pub max_v_samp_factor: c_int,
    /// `min_DCT_h_scaled_size` under `JPEG_LIB_VERSION >= 70`.
    pub min_DCT_h_scaled_size: c_int,
    /// `min_DCT_v_scaled_size` under `JPEG_LIB_VERSION >= 70`.
    pub min_DCT_v_scaled_size: c_int,
    pub total_iMCU_rows: JDimension,

    /// `JSAMPLE *sample_range_limit` — pointer to a range-limit table.
    pub sample_range_limit: *mut u8,

    // --- valid during a single scan ---------------------------------------
    pub comps_in_scan: c_int,
    pub cur_comp_info: [*mut JpegComponentInfoPublic; MAX_COMPS_IN_SCAN],
    pub MCUs_per_row: JDimension,
    pub MCU_rows_in_scan: JDimension,
    pub blocks_in_MCU: c_int,
    pub MCU_membership: [c_int; D_MAX_BLOCKS_IN_MCU],

    pub Ss: c_int,
    pub Se: c_int,
    pub Ah: c_int,
    pub Al: c_int,

    // --- derived from Se of first SOS marker (JPEG_LIB_VERSION >= 80) ----
    pub block_size: c_int,
    /// `const int *natural_order` — we expose a raw pointer; Rust code
    /// never dereferences it (libjpeg consumers read-only).
    pub natural_order: *const c_int,
    pub lim_Se: c_int,

    pub unread_marker: c_int,

    // --- opaque links to subobjects (callers only store these) ------------
    pub master: *mut c_void,
    pub main_controller: *mut c_void,
    pub coef: *mut c_void,
    pub post: *mut c_void,
    pub inputctl: *mut c_void,
    pub marker: *mut c_void,
    pub entropy: *mut c_void,
    pub idct: *mut c_void,
    pub upsample: *mut c_void,
    pub cconvert: *mut c_void,
    pub cquantize: *mut c_void,
}

// Compile-time: `JCOEF` is `short` (i16) in libjpeg, `c_short` in Rust. We
// keep the typedef here for readability in any future `coef_bits`-style
// fields we may add.
#[allow(dead_code)]
type JCoef = c_short;

// Global-state values mirror libjpeg's internal state machine.
//
// These are ABI, not private bookkeeping: `cinfo.global_state` is a public
// field of `jpeg_decompress_struct`, so a C consumer — or a stock libjpeg
// source file compiled against our headers — reads these numbers directly and
// compares them against the values in upstream `jpegint.h`.
//
// P4-104: the shim previously defined only the five states it sequenced on and
// gave `DSTATE_STOPPING` the value **206**, which upstream assigns to
// `DSTATE_RAW_OK`. A consumer inspecting `global_state` during
// `jpeg_finish_decompress` therefore read "start_decompress done, read_raw_data
// OK" from a decompressor that was actually looking for EOI. The full ladder is
// mirrored here so every value means what `jpegint.h` says it means; the ones
// the shim does not yet transition through are still declared, because their
// *numbering* is what makes the rest correct.
//
// `tests/decompress_state_constants.rs` cross-checks every value below against
// `references/libjpeg-turbo/src/jpegint.h`.
const DSTATE_START: c_int = 200; // after create_decompress
const DSTATE_INHEADER: c_int = 201; // reading header markers, no SOS yet
#[allow(dead_code)]
const DSTATE_READY: c_int = 202; // found SOS, ready for start_decompress
#[allow(dead_code)]
const DSTATE_PRELOAD: c_int = 203; // reading multiscan file in start_decompress
#[allow(dead_code)]
const DSTATE_PRESCAN: c_int = 204; // performing dummy pass for 2-pass quant
const DSTATE_SCANNING: c_int = 205; // start_decompress done, read_scanlines OK
#[allow(dead_code)]
const DSTATE_RAW_OK: c_int = 206; // start_decompress done, read_raw_data OK
#[allow(dead_code)]
const DSTATE_BUFIMAGE: c_int = 207; // expecting jpeg_start_output
#[allow(dead_code)]
const DSTATE_BUFPOST: c_int = 208; // looking for SOS/EOI in jpeg_finish_output
#[allow(dead_code)]
const DSTATE_RDCOEFS: c_int = 209; // reading file in jpeg_read_coefficients
const DSTATE_STOPPING: c_int = 210; // looking for EOI in jpeg_finish_decompress

/// Live `DecompressPrivate` instances, for the leak assertions in
/// `tests/capi_thread_affinity.rs` (P4-132, #463). Counted at construction
/// and in `Drop`, so it is right wherever the box is created or released.
static LIVE_DECOMPRESS_PRIVATE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Live `CompressPrivate` instances; the compress-side twin of
/// [`LIVE_DECOMPRESS_PRIVATE`].
static LIVE_COMPRESS_PRIVATE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Test hook (P4-132, #463): how many decompressors currently own private
/// state. A create on one thread followed by a destroy on another must bring
/// this back to where it started. Not part of the C ABI: the symbol is not
/// `extern "C"` and is not exported from the cdylib.
#[doc(hidden)]
pub fn live_decompress_private_count_for_tests() -> usize {
    LIVE_DECOMPRESS_PRIVATE.load(std::sync::atomic::Ordering::SeqCst)
}

/// Compress-side twin of [`live_decompress_private_count_for_tests`].
#[doc(hidden)]
pub fn live_compress_private_count_for_tests() -> usize {
    LIVE_COMPRESS_PRIVATE.load(std::sync::atomic::Ordering::SeqCst)
}

// ---------------------------------------------------------------------------
// Rust-owned `DecompressPrivate` state hangs off `cinfo->master`.
//
// `JpegDecompressPublic` mirrors the real libjpeg struct byte-for-byte, so
// we cannot append a trailing `priv_ptr` field — the caller allocates only
// `sizeof(struct jpeg_decompress_struct)` bytes, and writing past that
// boundary would corrupt stack/heap memory. Upstream keeps its own
// per-instance state behind the opaque `struct jpeg_decomp_master *master`
// slot (`jdmaster.c`), which no consumer dereferences, so the box lives
// there — exactly as the compress side keeps `CompressPrivate` behind
// `jpeg_compress_struct::master`. Created in `jpeg_CreateDecompress`,
// released in `jpeg_destroy_decompress` and nowhere else.
//
// P4-132 (#463): this used to be a `thread_local!` map keyed by the `cinfo`
// address. That made a `cinfo` unusable on any thread but its creator, and
// dropped its state when that thread exited — upstream's contract allows
// ownership transfer between threads, and FFmpeg's frame-threaded path does
// it. A field on the object moves with the object, costs nothing to look
// up, and leaves no key to collide when an address is reused: the destroy
// nulls the slot before any later create can fill it.
// ---------------------------------------------------------------------------

fn decompress_private_insert(cinfo: *mut c_void, private: Box<DecompressPrivate>) {
    // SAFETY: only `jpeg_CreateDecompress` calls this, after the ABI guards
    // have established that `cinfo` is a full, writable mirror.
    unsafe {
        (*(cinfo as *mut JpegDecompressPublic)).master = Box::into_raw(private) as *mut c_void;
    }
}

/// Take the private state back from `cinfo`, nulling the slot. The single
/// release point: after this, `decompress_private_raw` reports NULL.
fn decompress_private_remove(cinfo: *mut c_void) -> Option<Box<DecompressPrivate>> {
    let raw: *mut c_void = decompress_private_raw(cinfo);
    if raw.is_null() {
        return None;
    }
    // SAFETY: `raw` was produced by `Box::into_raw` in
    // `decompress_private_insert` and has not been released — the slot is
    // nulled here, in the only place that releases it.
    unsafe {
        (*(cinfo as *mut JpegDecompressPublic)).master = std::ptr::null_mut();
        Some(Box::from_raw(raw as *mut DecompressPrivate))
    }
}

/// Execute `f` with a mutable borrow on the private state for `cinfo`.
/// Returns `None` if no state was registered (caller forgot to invoke
/// `jpeg_CreateDecompress`, or is operating on a destroyed handle).
///
/// Used by the resync path's `store_resync_discarded` and
/// `resync_to_restart_impl`; it carried a stale `#[allow(dead_code)]` from
/// before those call sites existed, which the P4-141 criterion-4 inventory
/// mistook for evidence that the function was unreachable.
fn with_decompress_private<F, R>(cinfo: *mut c_void, f: F) -> Option<R>
where
    F: FnOnce(&mut DecompressPrivate) -> R,
{
    let raw: *mut c_void = decompress_private_raw(cinfo);
    // SAFETY: `raw` is either NULL or the live box installed by
    // `decompress_private_insert`; the closure's borrow ends before return.
    unsafe { priv_from_ptr(raw) }.map(f)
}

/// Private-state pointer for a `cinfo` the caller already holds a reference
/// to. The returned pointer is valid for as long as the `cinfo` handle exists
/// (i.e., until `jpeg_destroy_decompress`).
///
/// Reads `mem` and `master` *through* `c`. Reading them through the raw
/// `cinfo` instead would be a parent-tag access that invalidates `c` under
/// Stacked Borrows, and every entry point goes on to use `c` — Miri flags the
/// very next reborrow (found in review of P4-132). Use
/// [`decompress_private_raw`] only where no reference exists.
///
/// Returns NULL when the object was never created or was already destroyed:
/// `mem` is NULL on a zeroed object and on one a rejected create left behind
/// (P4-110), which are the reachable cases. A caller that hands over
/// uninitialised memory violates the pointer contract, exactly as it does on
/// the compress side and upstream.
fn decompress_private_of(c: &JpegDecompressPublic) -> *mut c_void {
    if c.mem.is_null() {
        return std::ptr::null_mut();
    }
    c.master
}

/// [`decompress_private_of`] for the places that hold only the raw `cinfo`:
/// the single release point and the ABI-visible source-manager callbacks,
/// which by the P4-109 discipline form no reference over the caller's
/// struct at all.
fn decompress_private_raw(cinfo: *mut c_void) -> *mut c_void {
    if common_mem_is_null(cinfo, COMMON_MEM_OFFSET) {
        return std::ptr::null_mut();
    }
    // SAFETY: a non-null `mem` means `jpeg_CreateDecompress` wrote the whole
    // mirror, so `master` lies inside the caller's allocation.
    unsafe { (*(cinfo as *const JpegDecompressPublic)).master }
}

/// Source-of-JPEG variants. The memory variant borrows into the caller's
/// buffer; the stdio variant owns a read-once copy of the file's bytes.
enum JpegSource {
    Memory { ptr: *const u8, len: usize },
    Owned(Vec<u8>),
    None,
}

impl JpegSource {
    fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            // SAFETY: lifetime tied to the caller-owned source buffer.
            // The libjpeg contract places the lifetime-management burden
            // on the application, consistent with upstream.
            JpegSource::Memory { ptr, len } => unsafe {
                if ptr.is_null() {
                    None
                } else {
                    Some(std::slice::from_raw_parts(*ptr, *len))
                }
            },
            JpegSource::Owned(v) => Some(v.as_slice()),
            JpegSource::None => None,
        }
    }

    /// Mutable access to the backing `Vec` when the source is `Owned`, so the
    /// P4-13 incremental drain can append freshly-pulled body bytes in place.
    fn as_owned_mut(&mut self) -> Option<&mut Vec<u8>> {
        match self {
            JpegSource::Owned(v) => Some(v),
            _ => None,
        }
    }
}

/// J_COLOR_SPACE numeric constants matching `jpeglib.h`. Only the
/// subset the decode entry points produce is enumerated here.
const JCS_UNKNOWN: c_int = 0;
const JCS_GRAYSCALE: c_int = 1;
const JCS_RGB: c_int = 2;
const JCS_YCBCR: c_int = 3;
const JCS_CMYK: c_int = 4;
const JCS_YCCK: c_int = 5;
const JCS_EXT_RGB: c_int = 6;
/// Rows of two bytes a pixel, although upstream reports three components for
/// them (`jdmaster.c` `jpeg_calc_output_dimensions`): only the colour space
/// says how wide the row is.
const JCS_RGB565: c_int = 16;

/// `J_DITHER_MODE`'s "no dithering" (`jpeglib.h`).
const JDITHER_NONE: c_int = 0;

/// Per-marker save configuration set by `jpeg_save_markers`.
///
/// Keyed by marker code (e.g. `0xFE` for `COM`, `0xE0..=0xEF` for `APPn`).
/// A `length_limit` of `0` disables saving; `u32::MAX` means "no limit".
#[derive(Default)]
struct MarkerSaveSettings {
    /// Saving enabled flags per marker code (256 entries).
    limits: std::collections::HashMap<u8, c_uint>,
}

/// Tagged wrapper around `JpegCoefficients` exposed as the opaque
/// handle that `jpeg_read_coefficients` returns to callers.
///
/// The leading `magic` field lets `jpeg_write_coefficients` validate
/// that the pointer it received actually came from this shim — a
/// foreign `jvirt_barray_ptr` produced by some other memory manager
/// (for example a stock libjpeg `jtransform_adjust_parameters`)
/// would not have this magic value, so we can reject it cleanly
/// instead of silently dereferencing arbitrary memory.
#[repr(C)]
struct CoefHandle {
    magic: u64,
    inner: libjpeg_turbo_rs::JpegCoefficients,
}

impl CoefHandle {
    /// Random-looking constant; chosen as the ASCII bytes of "RsCoefH"
    /// in little-endian followed by `'!'` to avoid colliding with any
    /// realistic struct prefix from a foreign library.
    const MAGIC: u64 = u64::from_le_bytes(*b"RsCoefH!");
}

/// Process-global registry mapping the `jvirt_barray_ptr*` array
/// returned by `jpeg_read_coefficients` to the parsed `CoefHandle` it
/// was built alongside. `jpeg_write_coefficients` consults this table
/// so the in-process round-trip path (read coefficients, immediately
/// write coefficients without touching them) can shortcut to the
/// CoefHandle's `JpegCoefficients` and skip rebuilding from individual
/// barray reads. Foreign arrays produced by a stock `transupp` /
/// `jtransform_adjust_parameters` won't appear in the table and fall
/// through to the slower materialise-from-barrays path.
///
/// Pointers are stored as `usize` because raw pointers don't implement
/// `Send`; we cast back to the appropriate pointer type at the call
/// site, which is sound because the lifetimes are managed by the
/// owning cinfo (registry entries are removed in
/// `jpeg_destroy_decompress` / `jpeg_finish_decompress` /
/// `jpeg_abort_decompress` before the storage is freed).
fn coef_array_to_handle_table() -> &'static std::sync::Mutex<std::collections::HashMap<usize, usize>>
{
    static TABLE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<usize, usize>>> =
        std::sync::OnceLock::new();
    TABLE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

fn coef_register_array(array_ptr: *const c_void, handle_ptr: *const CoefHandle) {
    if let Ok(mut t) = coef_array_to_handle_table().lock() {
        t.insert(array_ptr as usize, handle_ptr as usize);
    }
}

fn coef_lookup_handle(array_ptr: *const c_void) -> Option<*const CoefHandle> {
    coef_array_to_handle_table()
        .lock()
        .ok()
        .and_then(|t| t.get(&(array_ptr as usize)).copied())
        .map(|p| p as *const CoefHandle)
}

fn coef_unregister_array(array_ptr: *const c_void) {
    if let Ok(mut t) = coef_array_to_handle_table().lock() {
        t.remove(&(array_ptr as usize));
    }
}

/// Owned-marker node backing `JpegDecompressPublic::marker_list`. The
/// caller (stock `transupp::jcopy_markers_execute`, etc.) iterates the
/// linked list through the `public` field and reads `data` for the
/// payload — both must stay valid until the cinfo is destroyed. We
/// keep `payload` here so the byte buffer outlives `public.data`.
struct OwnedMarker {
    public: JpegMarkerStructPublic,
    /// Backing storage for `public.data`, with [`MARKER_PADDING`] zeros behind
    /// the `data_length` bytes. Held in a Box so its address is stable across
    /// `marker_list_storage` Vec resizes.
    payload: Box<[u8]>,
}

/// Zeros behind a saved marker's data.
///
/// Upstream keeps the data behind the list node in one block, whose size is
/// rounded up to 32 bytes and has 31 to spare for the alignment
/// (jdmarker.c:782-790, `alloc_large` in jmemmgr.c). That leaves 7 to 54 bytes
/// behind the data where `malloc` aligns to 16. A program that takes a comment
/// for a string, or looks for a signature before it looks at the length, reads
/// them. Here the data is a block of its own, and an empty one was no memory
/// at all (P4-365).
const MARKER_PADDING: usize = 64;

/// A heap value whose address the library publishes to C, as `cinfo->src`
/// or `cinfo->dest`, owned through the one raw pointer `Box::leak` returned.
///
/// Upstream allocates those managers once, in the permanent pool, and writes
/// them only through the pointer it published (`jdatasrc.c:213-249, 258-289`,
/// `jdatadst.c:207-233, 251-291`), so a copy a caller holds stays usable until
/// `jpeg_destroy`. A `Box` field would not keep that promise under Rust's
/// aliasing rules: a write through the `Box`, or a `&mut` taken from it even
/// to compare addresses, takes the published pointer's permission away, and
/// the caller's next read through its copy is undefined behaviour (P4-335).
/// So the library reads and writes the value only through [`as_ptr`], the
/// same pointer C holds. Its accesses from the owning state are raw place
/// expressions that form no reference covering the whole value; the installed
/// callbacks that do form one, the destination callbacks through
/// `owned_dest_mut` and `noop_skip_input_data`, derive it from `cinfo->dest` /
/// `cinfo->src`, that same pointer. The `&mut` an entry point holds on the
/// owning private state covers only this struct's pointer field.
///
/// The raw pointer makes this type neither `Send` nor `Sync`. The private
/// states already were neither (they hold other raw pointers), and nothing
/// needs either.
///
/// [`as_ptr`]: PublishedBox::as_ptr
pub(crate) struct PublishedBox<T> {
    value: std::ptr::NonNull<T>,
}

impl<T> PublishedBox<T> {
    pub(crate) fn new(value: T) -> Self {
        Self {
            value: std::ptr::NonNull::from(Box::leak(Box::new(value))),
        }
    }

    /// The value's address, the same for its whole life: what the library
    /// publishes, and the only path it uses to the value.
    pub(crate) fn as_ptr(&self) -> *mut T {
        self.value.as_ptr()
    }
}

impl<T> Drop for PublishedBox<T> {
    fn drop(&mut self) {
        // SAFETY: `self.value` came from `Box::leak` in `new`, and only this
        // `drop` frees it, once.
        drop(unsafe { Box::from_raw(self.value.as_ptr()) });
    }
}

/// Rust-side private state, boxed behind `JpegDecompressPublic::master`.
/// Freed in `jpeg_destroy_decompress`.
struct DecompressPrivate {
    source: JpegSource,
    /// Owned storage backing the caller-visible `JpegSourceMgr`. Its
    /// [`PublishedBox::as_ptr`] is what `public.src` holds, and the library
    /// reads and writes the manager only through that pointer (P4-335).
    source_mgr: Option<PublishedBox<JpegSourceMgr>>,
    /// Last error message for debugging. Held here because libjpeg's
    /// `format_message` callback expects it.
    last_error: CString,
    /// Decoded image buffer, built lazily on `jpeg_start_decompress`.
    decoded: Option<libjpeg_turbo_rs::Image>,
    /// Saved DCT coefficients, populated by `jpeg_read_coefficients`.
    /// Held in `Box<CoefHandle>` so the address is pinned across reuses
    /// of the cinfo. `coef_array_to_handle_table` maps the
    /// caller-visible `jvirt_barray_ptr*` array address back to this
    /// CoefHandle so an in-process `jpeg_write_coefficients` can
    /// shortcut to the cached `JpegCoefficients`.
    coefficients: Option<Box<CoefHandle>>,
    /// Caller-visible `jvirt_barray_ptr*` array returned from the most
    /// recent `jpeg_read_coefficients`. Storage is owned by the cinfo's
    /// `JpegMemoryMgr` (JPOOL_IMAGE), so the pointer is valid until the
    /// cinfo is destroyed; we keep it here to deregister from the
    /// global side table on destroy/abort/finish to avoid table leaks.
    coef_array_ptr: *mut c_void,
    /// `jpeg_save_markers` settings; consumed by `jpeg_read_header` when the
    /// header is (re-)parsed so saved markers land in `Image.saved_markers`.
    marker_save: MarkerSaveSettings,
    /// Custom marker processors registered via `jpeg_set_marker_processor`.
    /// Keyed by marker code; invoked after the marker bytes are buffered.
    #[allow(clippy::type_complexity)]
    marker_processors: std::collections::HashMap<u8, MarkerParserFn>,
    /// The 8-bit rows `jpeg_start_decompress` accepted and published
    /// (P4-353). The decode runs on this and not on the public fields: the
    /// caller sized its rows from what the start published, and can have
    /// changed the fields since, above all when a suspending source postpones
    /// the decode to the first read.
    row_request: Option<RowRequest>,
    /// Whether the start accepted raw-data output, and so published no row.
    /// The state does not say so in buffered-image mode (P4-13), and
    /// `raw_data_out` is the application's to change (P4-353).
    raw_accepted: bool,
    /// The window `jpeg_crop_scanline` or `jpeg12_crop_scanline` cut from the
    /// rows, applied when they are copied. libjpeg allows the crop only
    /// *before* the first read, when nothing may have been decoded yet, so it
    /// is kept apart from the decoded samples (P4-267).
    crop: Option<CropWindow>,
    /// Upstream's `has_multiple_scans` bit, recorded at `jpeg_read_header`:
    /// `(comps_in_scan < num_components) || progressive_mode`
    /// (`jdinput.c:153-156`). TRUE for non-interleaved *sequential* streams
    /// too, which `progressive_mode` alone misses.
    has_multiple_scans: bool,
    /// Upstream's `master->lossless`, recorded at `jpeg_read_header` (SOF3 or
    /// SOF11). Lossless output is never scaled (`jdmaster.c`
    /// `jpeg_core_output_dimensions`), so output dimensions depend on it.
    is_lossless: bool,
    /// The frame's colour space as upstream's `default_decompress_parms`
    /// classifies it (`jdapimin.c`: JFIF, then the Adobe transform, then the
    /// component IDs), recorded at `jpeg_read_header`.
    frame_color_space: c_int,
    /// The label `jpeg_read_header` published in `jpeg_color_space` instead.
    /// It differs from `frame_color_space` for an RGB-coded 3-component frame
    /// and a YCCK-coded 4-component one, because the header labels every
    /// 3-component frame YCbCr and every 4-component frame CMYK (P4-99).
    header_color_space: c_int,
    /// Which family installed `source_mgr` (P4-109, #469): upstream keys
    /// the reuse check on `init_source` identity, but Rust fn-pointer
    /// comparison is not ICF-safe, so the shim records the family
    /// explicitly and compares `c.src` against its own box address.
    source_mgr_kind: ShimSourceKind,
    /// The caller's `FILE *` from `jpeg_stdio_src` (P4-109, #469). Never
    /// closed by the shim; reads go through C `fread` so the stream's stdio
    /// buffer and fd offset behave as stock's `jdatasrc.c` reader once an
    /// image is finished. Before that the drain is ahead of stock's lazy
    /// reader (P4-164 gap 4, #752).
    stdio_file: *mut c_void,
    /// Whether the next stdio fill is the first for this datastream —
    /// stock's `start_of_file`, deciding `JERR_INPUT_EMPTY` vs the
    /// fake-EOI warning path.
    stdio_start_of_file: bool,
    /// Bytes read from the caller's `FILE *` but not yet handed to the
    /// library: the chunked stdio drain parks its post-EOI overshoot here
    /// while the decode runs. When the drained source drops (finish,
    /// abort, a tables-only header), up to one chunk of it moves into
    /// `stdio_fill_backing` as the published window — stock's post-finish
    /// `bytes_in_buffer` (P4-164 gap 1). Whatever remains is consumed by
    /// whichever comes first: the next drain appends it after the window
    /// (back-to-back JPEGs closer than one chunk survive handle reuse), or
    /// `stdio_fill_input_buffer` serves it before touching the stream again.
    stdio_remainder: Vec<u8>,
    /// The stdio source's permanent read buffer
    /// ([`STDIO_INPUT_BUF_SIZE`] bytes): `stdio_fill_input_buffer` freads
    /// into it and publishes windows from it, and a source drop publishes the
    /// post-EOI leftover from it (`retire_window_over_owned_source`), so
    /// `next_input_byte` is address-stable for the handle's life — stock
    /// allocates its
    /// `INPUT_BUF_SIZE` buffer once from `JPOOL_PERMANENT` in
    /// `jpeg_stdio_src` and never moves it. Allocated by the first
    /// `jpeg_stdio_src` on this handle (`Box::into_raw`), reused by later
    /// installs, freed in `Drop`. Kept apart from `stdio_remainder`, whose
    /// Vec the next drain empties and, at the EOI, replaces (`split_off`) —
    /// a window published over it would dangle.
    stdio_fill_backing: *mut u8,
    /// Owned backing for `JpegDecompressPublic::comp_info`. Populated in
    /// `jpeg_read_header`; the public struct exposes a raw pointer into
    /// this vector so real libjpeg callers can iterate components.
    comp_info_storage: Vec<JpegComponentInfoPublic>,
    /// Owned backing for `JpegDecompressPublic::marker_list`. Each
    /// `OwnedMarker` holds both the public C-ABI struct (visible to
    /// callers like stock `transupp::jcopy_markers_execute`) and the
    /// payload bytes the `data` field points into. Populated by
    /// `jpeg_read_header` after parsing the source markers. The list
    /// stays alive until the cinfo is destroyed / `jpeg_abort` is
    /// called (matches stock libjpeg-turbo's marker_list lifetime).
    ///
    /// `Box<OwnedMarker>` (rather than the smaller `OwnedMarker`) is
    /// deliberate: the cinfo's `marker_list` raw pointer points
    /// directly at `OwnedMarker::public`, so each node's address must
    /// stay stable across any future resize / clear / push pattern.
    /// `Box` puts each node in its own pinned heap allocation, which
    /// `Vec<OwnedMarker>` would not.
    #[allow(clippy::vec_box)]
    marker_list_storage: Vec<Box<OwnedMarker>>,
    /// Partial buffer accumulated by `drain_caller_source_mgr` across
    /// suspending retries. Empty when no bridge is active or when the
    /// previous bridge run committed to `JpegSource::Owned`. Held
    /// separately from `source` so a caller's `fill_input_buffer`
    /// returning `FALSE` (suspend) doesn't lose the bytes already
    /// drained via `next_input_byte` advances; the next retry resumes
    /// from the partial accumulator instead of asking the caller for
    /// the same bytes again (which the caller's source manager has
    /// already considered "consumed").
    bridge_partial: Vec<u8>,
    /// `TRUE` once `jpeg_read_header` has completed successfully.
    /// `jpeg_consume_input` consults it so a buffered/progressive
    /// caller polling input after the header is already parsed
    /// doesn't re-trigger header parsing — that would reset
    /// header-derived defaults (`out_color_space`, `comp_info`,
    /// quantize_colors, etc.) and clobber any post-header tweaks the
    /// caller made between `jpeg_read_header` and the next
    /// `consume_input` poll. Cleared in `jpeg_finish_decompress` /
    /// `jpeg_abort_decompress` so a reuse of the same handle re-parses
    /// the new image.
    header_parsed_ok: bool,
    /// Lazily materialised raw-plane cache populated on the first
    /// `jpeg_read_raw_data` call (8-bit baseline/progressive only).
    /// Subsequent calls deliver further iMCU rows from this cache.
    raw_image_cache: Option<libjpeg_turbo_rs::RawImage>,
    /// 12-bit counterpart to `raw_image_cache`. Populated on the first
    /// `jpeg12_read_raw_data` call from
    /// `libjpeg_turbo_rs::raw_data_12::decompress_raw_12`. The 8-bit and
    /// 12-bit caches are mutually exclusive on a single cinfo
    /// (selected by `data_precision`); `raw_rows_consumed` is shared
    /// since its row-count semantics don't depend on element type.
    raw_image_cache_12: Option<libjpeg_turbo_rs::raw_data_12::RawImage12>,
    /// Per-component row cursor into `raw_image_cache` /
    /// `raw_image_cache_12`. Entry `i` is the number of rows already
    /// delivered for component `i`.
    raw_rows_consumed: Vec<usize>,
    /// Bytes from a previously-parsed tables-only abbreviated datastream
    /// (libjpeg.txt §6: SOI + DQT/DHT/DAC + EOI, no SOF/SOS), with the
    /// trailing `FF D9` (EOI) already stripped so a subsequent strip
    /// stream can be spliced after these bytes to form a single
    /// self-contained JPEG. Set by `jpeg_read_header` when it detects a
    /// tables-only input and returns `JPEG_HEADER_TABLES_ONLY`. Consumed
    /// (read; never cleared) by subsequent `jpeg_read_header` calls so
    /// `Decoder::new` sees a complete tables+image stream. The libtiff
    /// `JPEGTables` field flow needs this — libtiff calls
    /// `jpeg_read_header` first on the bare tables blob, then on each
    /// strip's image-without-tables payload.
    tables_only_prefix: Option<Vec<u8>>,
    /// P4-13: `TRUE` when `jpeg_read_header` returned `JPEG_HEADER_OK` from a
    /// *suspending* source manager that had delivered the header (through the
    /// first SOS) but not yet the full body (entropy + remaining scans + EOI).
    /// While set, `jpeg_consume_input` drives the body drain in lock-step with
    /// the source manager (returning `JPEG_REACHED_SOS` / `JPEG_REACHED_EOI` /
    /// `JPEG_SUSPENDED`), and pixel decode is deferred until the body is
    /// complete. Only ever set when `fill_input_buffer` returns `FALSE` mid-body
    /// — so non-suspending consumers (libtiff, Pillow's `mem_src`, djpeg) never
    /// take this path and keep the original fully-buffered behaviour.
    body_incomplete: bool,
    /// Offset into `source` from which `scan_next_boundary` resumes looking for
    /// the next scan / EOI. Starts at the first byte of entropy data (one past
    /// the first SOS header) and advances past each boundary `consume_input`
    /// reports. While the header arrives, the same for the walk to that SOS
    /// through `bridge_partial`.
    body_scan_cursor: usize,
    /// Mirror of upstream's `cinfo->marker->discarded_bytes`
    /// (`jpegint.h:395`), accumulated by the resync scan-forward so a scan
    /// split by suspension still reports the whole span in
    /// `JWRN_EXTRANEOUS_DATA` (P4-97, #469). Zeroed where upstream's
    /// `reset_marker_reader` runs — the fresh-datastream parse — and by a
    /// successful scan's own flush.
    resync_discarded_bytes: c_int,
    /// `TRUE` once the EOI marker has been drained into `source`, i.e. the input
    /// is complete and the buffered decode can run.
    eoi_seen: bool,
    /// Lazily decoded 12-/16-bit samples for the `jpeg12_*` / `jpeg16_*`
    /// scanline entry points. Used to sit in a second `thread_local!` map
    /// keyed by this box's address (P4-132, #463); living here it is released
    /// with the box and moves threads with it.
    high_precision: HighPrecisionSlot,
}

impl Default for DecompressPrivate {
    fn default() -> Self {
        LIVE_DECOMPRESS_PRIVATE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            source: JpegSource::None,
            source_mgr: None,
            last_error: CString::new("No error").expect("static"),
            decoded: None,
            coefficients: None,
            coef_array_ptr: std::ptr::null_mut(),
            marker_save: MarkerSaveSettings::default(),
            marker_processors: std::collections::HashMap::new(),
            row_request: None,
            raw_accepted: false,
            crop: None,
            has_multiple_scans: false,
            is_lossless: false,
            frame_color_space: JCS_UNKNOWN,
            header_color_space: JCS_UNKNOWN,
            source_mgr_kind: ShimSourceKind::Mem,
            stdio_file: std::ptr::null_mut(),
            stdio_start_of_file: true,
            stdio_remainder: Vec::new(),
            stdio_fill_backing: std::ptr::null_mut(),
            comp_info_storage: Vec::new(),
            marker_list_storage: Vec::new(),
            bridge_partial: Vec::new(),
            header_parsed_ok: false,
            resync_discarded_bytes: 0,
            raw_image_cache: None,
            raw_image_cache_12: None,
            raw_rows_consumed: Vec::new(),
            tables_only_prefix: None,
            body_incomplete: false,
            body_scan_cursor: 0,
            eoi_seen: false,
            high_precision: HighPrecisionSlot::default(),
        }
    }
}

impl DecompressPrivate {
    /// Drop everything the reads serve rows from: the decoded samples and the
    /// raw planes of every precision, the crop window, and the request they
    /// were decoded for.
    ///
    /// All of it belongs to one start of one image. What outlived its image
    /// was copied into rows the caller had sized for the next one: the
    /// 12/16-bit samples after an abort (P4-267), the 8-bit crop window after
    /// a finish (P4-353). The header, the start, finish and abort all call
    /// this, so a new field of that kind has one list to be on.
    fn drop_rows(&mut self) {
        self.decoded = None;
        self.row_request = None;
        self.raw_accepted = false;
        self.crop = None;
        self.raw_image_cache = None;
        self.raw_image_cache_12 = None;
        self.raw_rows_consumed.clear();
        self.high_precision = HighPrecisionSlot::default();
    }
}

impl Drop for DecompressPrivate {
    fn drop(&mut self) {
        LIVE_DECOMPRESS_PRIVATE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        // The `jvirt_barray_ptr*` array we returned from
        // `jpeg_read_coefficients` was allocated through this
        // cinfo's `JpegMemoryMgr` (JPOOL_IMAGE) and is freed when the
        // pool is freed. The `CoefHandle` it pointed at lives inside
        // this struct and is about to drop. Remove the global
        // side-table entry now so a future cinfo cannot accidentally
        // get a stale handle pointer if the address happens to be
        // reused by the system allocator.
        if !self.coef_array_ptr.is_null() {
            coef_unregister_array(self.coef_array_ptr as *const c_void);
            self.coef_array_ptr = std::ptr::null_mut();
        }
        if !self.stdio_fill_backing.is_null() {
            // SAFETY: allocated by `jpeg_stdio_src` via
            // `Box::into_raw(Box::new([0u8; STDIO_INPUT_BUF_SIZE]))` and
            // never freed elsewhere.
            unsafe {
                drop(Box::from_raw(
                    self.stdio_fill_backing as *mut [u8; STDIO_INPUT_BUF_SIZE],
                ));
            }
            self.stdio_fill_backing = std::ptr::null_mut();
        }
    }
}

/// C function pointer for a marker parser method.
///
/// `libjpeg` declares this as
/// `typedef boolean (*jpeg_marker_parser_method)(j_decompress_ptr cinfo)`.
/// We do not dispatch to the callback during decode (our shim consumes
/// markers through `Decoder::set_marker_processor`), but we retain the
/// pointer so `jpeg_set_marker_processor` remains a faithful no-op for
/// ABI consumers that install a handler and expect later introspection.
type MarkerParserFn = unsafe extern "C" fn(*mut c_void) -> CBoolean;

// ---------------------------------------------------------------------------
// Helpers: validate and reach into the caller's `cinfo`.
// ---------------------------------------------------------------------------

/// Interpret `cinfo` as our public struct. Returns `None` for NULL; does
/// not otherwise validate content.
///
/// # Safety
/// Caller must guarantee that `cinfo` either is NULL or points to a
/// valid `JpegDecompressPublic`-sized allocation.
unsafe fn cinfo_mut<'a>(cinfo: *mut c_void) -> Option<&'a mut JpegDecompressPublic> {
    if cinfo.is_null() {
        None
    } else {
        Some(unsafe { &mut *(cinfo as *mut JpegDecompressPublic) })
    }
}

/// Dereference the private state for a `cinfo` handle, installed behind
/// `master` by `jpeg_CreateDecompress`.
///
/// `priv_ptr` is expected to be the value returned by
/// `decompress_private_raw(cinfo)` — we keep the parameter name for
/// compatibility with the former field-based API.
///
/// Returns `None` when no private state is registered, which happens if
/// the caller skipped `jpeg_CreateDecompress` or the handle was already
/// destroyed.
///
/// # Safety
/// `priv_ptr` must either be NULL or point to a live `DecompressPrivate`
/// whose lifetime is tied to the current `cinfo` handle (see
/// [`decompress_private_raw`]).
unsafe fn priv_from_ptr<'a>(priv_ptr: *mut c_void) -> Option<&'a mut DecompressPrivate> {
    if priv_ptr.is_null() {
        None
    } else {
        Some(unsafe { &mut *(priv_ptr as *mut DecompressPrivate) })
    }
}

// ---------------------------------------------------------------------------
// `jpeg_std_error` — subtask FFI A1-11 #2.
// ---------------------------------------------------------------------------

/// Default `error_exit` callback, that of `jerror.c`: it prints the message and
/// ends the program with `EXIT_FAILURE` (P4-160). An application that goes on
/// after an error installs its own, which leaves with `longjmp` as a rule.
///
/// Upstream destroys the object before it leaves, to have temporary files
/// deleted. This port makes none, and the process gives its memory back.
unsafe extern "C" fn default_error_exit(cinfo: *mut c_void) {
    // Read `err` through the `jpeg_common_fields` prefix rather than a full
    // mirror reference. This handler is what `jpeg_Create*`'s ABI guards reach
    // when the caller declared a *smaller* struct — the case those guards
    // exist for — so forming `&mut JpegDecompressPublic` here would be
    // undefined on exactly the path being made safe. It would also be the
    // wrong mirror half the time: the compressor shares this handler.
    if !cinfo.is_null() {
        // SAFETY: `err` is the first field of every JPEG object, so it is
        // inside whatever the caller allocated, whichever ABI it compiled
        // against. The hook may write to its manager, so only raw reads.
        unsafe {
            let err: *mut JpegErrorMgr = (cinfo as *const *mut JpegErrorMgr).read();
            if !err.is_null() {
                if let Some(output_message) = std::ptr::addr_of!((*err).output_message).read() {
                    output_message(cinfo);
                }
            }
        }
    }
    std::process::exit(1);
}

unsafe extern "C" fn default_emit_message(cinfo: *mut c_void, msg_level: c_int) {
    // Mirror libjpeg's `emit_message` contract from jerror.c so callers
    // that follow the documented protocol (counting warnings via
    // `num_warnings`, gating "first warning" printing on
    // `num_warnings == 0`) interoperate correctly:
    //   * msg_level < 0 → warning. Route to `output_message` only when this
    //     is the first warning OR trace_level >= 3, then bump
    //     `num_warnings` — that order is upstream's, and the note at the
    //     call site below says why it is load-bearing.
    //   * msg_level >= 0 → trace. Route to `output_message` only when
    //     `msg_level <= trace_level`.
    if cinfo.is_null() {
        return;
    }
    // Raw reads/writes only: `output_message` may be a caller's hook that
    // inspects or mutates the same `jpeg_error_mgr`, so no Rust reference may
    // be live across that call.
    unsafe {
        let err_pp: *const *mut JpegErrorMgr = cinfo as *const *mut JpegErrorMgr;
        let err_ptr: *mut JpegErrorMgr = err_pp.read();
        if err_ptr.is_null() {
            return;
        }
        let trace_level: c_int = std::ptr::addr_of!((*err_ptr).trace_level).read();
        if msg_level < 0 {
            // Match libjpeg-turbo's jerror.c::emit_message order: route
            // to `output_message` first (so a custom output hook still
            // sees `num_warnings == 0` on the first warning, the way
            // libjpeg's example callers expect), then increment.
            let num_warnings: c_long = std::ptr::addr_of!((*err_ptr).num_warnings).read();
            if num_warnings == 0 || trace_level >= 3 {
                if let Some(out) = std::ptr::addr_of!((*err_ptr).output_message).read() {
                    out(cinfo);
                }
            }
            // Re-read before incrementing: the hook above may have touched
            // the counter, and upstream increments whatever is there.
            let after: c_long = std::ptr::addr_of!((*err_ptr).num_warnings).read();
            std::ptr::addr_of_mut!((*err_ptr).num_warnings).write(after.saturating_add(1));
        } else if msg_level <= trace_level {
            if let Some(out) = std::ptr::addr_of!((*err_ptr).output_message).read() {
                out(cinfo);
            }
        }
    }
}

/// One raw `write` of the whole line to file descriptor 2.
///
/// Not `std::io::stderr()`: its lock is Rust-side only, so in a mixed C/Rust
/// process a host's `fprintf(stderr, ...)` can land between two locked Rust
/// writes and corrupt the line — and on a Windows console the Rust handle
/// round-trips through UTF-16, rejecting the non-UTF-8 bytes a
/// caller-installed formatter or a locale-encoded `%s` may produce. C's
/// `stderr` is unbuffered, so upstream's `fprintf(stderr, "%s\n", buffer)`
/// reaches the descriptor as one write; assembling the line first and issuing
/// one `write(2)` is byte-preserving on every platform and cannot be split by
/// the host's own stdio output. Partial writes advance; errors stop, as
/// unchecked as upstream's `fprintf`.
fn write_line_to_stderr_fd(line: &[u8]) {
    #[cfg(unix)]
    extern "C" {
        fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
    }
    #[cfg(windows)]
    extern "C" {
        #[link_name = "_write"]
        fn write(fd: c_int, buf: *const c_void, count: c_uint) -> c_int;
    }
    let mut sent: usize = 0;
    while sent < line.len() {
        // SAFETY: the range is inside `line`; fd 2 is the process's stderr.
        let n: isize = unsafe {
            #[cfg(unix)]
            {
                write(2, line[sent..].as_ptr() as *const c_void, line.len() - sent)
            }
            #[cfg(windows)]
            {
                write(
                    2,
                    line[sent..].as_ptr() as *const c_void,
                    (line.len() - sent) as c_uint,
                ) as isize
            }
        };
        if n <= 0 {
            return;
        }
        sent += n as usize;
    }
}

unsafe extern "C" fn default_output_message(cinfo: *mut c_void) {
    // Upstream (`jerror.c:95-110`): render through the *installed*
    // `format_message` — a caller that overrides only the formatter still
    // owns the text — then `fprintf(stderr, "%s\n", buffer)`. P4-146
    // criterion 4 (#518).
    //
    // Allocation-free on purpose: this runs on error paths, including the
    // ones that report allocation failure.
    if cinfo.is_null() {
        return;
    }
    // SAFETY: the error path reads only the leading `err` pointer, which
    // every caller-shaped cinfo carries; raw reads only, since the formatter
    // callback may inspect the same object.
    unsafe {
        let err_pp: *const *mut JpegErrorMgr = cinfo as *const *mut JpegErrorMgr;
        let err_ptr: *mut JpegErrorMgr = err_pp.read();
        if err_ptr.is_null() {
            return;
        }
        let Some(fmt) = std::ptr::addr_of!((*err_ptr).format_message).read() else {
            return;
        };
        // One extra slot for the newline: the line goes to the descriptor as
        // a single write (see `write_line_to_stderr_fd`).
        let mut buffer: [u8; JMSG_LENGTH_MAX + 1] = [0; JMSG_LENGTH_MAX + 1];
        fmt(cinfo, buffer.as_mut_ptr());
        let len: usize = buffer[..JMSG_LENGTH_MAX]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(JMSG_LENGTH_MAX);
        buffer[len] = b'\n';
        write_line_to_stderr_fd(&buffer[..len + 1]);
    }
}

// Upstream `JERR_*` message codes as they resolve at `JPEG_LIB_VERSION = 80`.
//
// Some are reachable only through `classic_error_for`'s table, which the
// compiler cannot see through, and a few are staged for call sites P4-100's
// remaining scope converts; `capi_classic_error_codes.rs` cross-checks every
// one of them against a reference v8 build regardless of whether it is wired
// yet, so an unused constant is still a verified constant.
//
// The values are positions in `jerror.h`'s `JMESSAGE` list with the
// version-gated entries applied (`JERR_ARITH_NOTIMPL` is v6b-only —
// `#if JPEG_LIB_VERSION < 70`; `JERR_BAD_CROP_SPEC`, `JERR_BAD_DROP_SAMPLING`
// and `JERR_NO_ARITH_TABLE` are v7+). Consumers compare `err->msg_code`
// against the enum from their own `jerror.h`, so these must stay exact.
// Coverage is uneven: `tests/capi_classic_dest_ownership.rs` cross-checks
// `JERR_BUFFER_SIZE` and `JERR_FILE_WRITE` against a reference v8 build,
// `tests/capi_classic_lifecycle_pathological.rs` pins `JERR_CANT_SUSPEND`
// against upstream's own enum, and `JERR_OUT_OF_MEMORY`'s memory-destination
// cases (10, 12) are pinned by `tests/capi_alloc_failure_injection.rs`, which
// forces the `malloc` failure that reaches them (P4-120).
#[allow(dead_code)]
/// "DCT coefficient (lossy) or spatial difference (lossless) out of range"
const JERR_BAD_DCT_COEF: c_int = 6;
#[allow(dead_code)]
/// "Bogus marker length"
const JERR_BAD_LENGTH: c_int = 12;
#[allow(dead_code)]
/// "Unsupported JPEG data precision %d"
const JERR_BAD_PRECISION: c_int = 16;
#[allow(dead_code)]
/// "Improper call to JPEG library in state %d"
const JERR_BAD_STATE: c_int = 21;

/// "Sampling factors too large for interleaved scan" (`jcmaster.c`).
const JERR_BAD_MCU_SIZE: c_int = 14;
/// "Bogus sampling factors" (`jcmaster.c`).
const JERR_BAD_SAMPLING: c_int = 19;
/// "Fractional sampling not implemented yet" (`jcsample.c`).
const JERR_FRACT_SAMPLE_NOTIMPL: c_int = 39;

/// `jerror.h`: "Wrong JPEG library version: library is %d, caller expects %d".
/// `ERREXIT2`, so parm0 is the *library's* version and parm1 the caller's.
/// Measured against a real libjpeg by `create_abi_guards_oracle.c`.
const JERR_BAD_LIB_VERSION: c_int = 13;

/// `jerror.h`: "JPEG parameter struct mismatch: library thinks size is %u,
/// caller expects %u". parm0 is the library's `sizeof`, parm1 the caller's.
const JERR_BAD_STRUCT_SIZE: c_int = 22;

/// The ABI this shim implements. `jpeg_create_*` expands to a call carrying
/// this value, and a caller compiled against a different libjpeg carries
/// theirs — which is the whole point of the check.
const JPEG_LIB_VERSION_IMPLEMENTED: c_int = 80;
#[allow(dead_code)]
/// "Buffer passed to JPEG library is too small"
const JERR_BUFFER_SIZE: c_int = 24;
#[allow(dead_code)]
/// "Empty input file" — raised by `jpeg_mem_src` for a NULL or zero-length
/// buffer (`jdatasrc.c`). Index derived from `jerror.h`'s JMESSAGE order and
/// cross-checked against the four codes already pinned above, which the raw
/// ordinal overshoots by exactly one.
const JERR_INPUT_EMPTY: c_int = 43;
#[allow(dead_code)]
/// "Suspension not allowed here"
const JERR_CANT_SUSPEND: c_int = 25;
#[allow(dead_code)]
/// "Output file write error --- out of disk space?"
const JERR_FILE_WRITE: c_int = 38;
#[allow(dead_code)]
/// "Input file read error"
const JERR_FILE_READ: c_int = 37;
#[allow(dead_code)]
/// "Maximum supported image dimension is %u pixels"
const JERR_IMAGE_TOO_BIG: c_int = 42;
#[allow(dead_code)]
/// "Premature end of input file"
const JERR_INPUT_EOF: c_int = 44;
#[allow(dead_code)]
/// "Requested features are incompatible"
const JERR_NOTIMPL: c_int = 48;
/// "Unsupported color conversion request" (`jdcolor.c`).
const JERR_CONVERSION_NOTIMPL: c_int = 28;
/// "Invalid crop request" (`jdapistd.c` `jpeg_crop_scanline`, NULL out-parameter).
const JERR_BAD_CROP_SPEC: c_int = 5;
#[allow(dead_code)]
/// "JPEG datastream contains no image"
const JERR_NO_IMAGE: c_int = 53;
/// "Not a JPEG file: starts with 0x%02x 0x%02x"
const JERR_NO_SOI: c_int = 55;
#[allow(dead_code)]
/// "Insufficient memory (case %d)"
const JERR_OUT_OF_MEMORY: c_int = 56;
/// "Invalid JPEG file structure: two SOI markers" (`jdmarker.c` `get_soi`).
const JERR_SOI_DUPLICATE: c_int = 63;
#[allow(dead_code)]
/// "Application transferred too few scanlines"
const JERR_TOO_LITTLE_DATA: c_int = 69;
/// Row width in samples, refusing what upstream refuses.
///
/// `jcmaster.c:190-194` computes `image_width * input_components` as a `long`
/// and rejects it when it is not representable as `JDIMENSION`:
///
/// ```c
/// samplesperrow = (long)cinfo->image_width * (long)cinfo->input_components;
/// jd_samplesperrow = (JDIMENSION)samplesperrow;
/// if ((long)jd_samplesperrow != samplesperrow) ERREXIT(cinfo, JERR_WIDTH_OVERFLOW);
/// ```
///
/// Checking only for `usize` overflow is not the same test on a 64-bit host: a
/// 4 GiB row fits `usize` and would sail past, while the C library we replace
/// errors. The bound is `JDimension::MAX` on every target.
fn checked_samples_per_row(width: usize, input_components: usize) -> Option<usize> {
    width
        .checked_mul(input_components)
        .filter(|samples| *samples <= JDimension::MAX as usize)
}

/// Total byte span of a staging buffer, refusing what cannot be allocated.
///
/// `checked_mul` alone is not the right test. A 32-bit target can produce a
/// product that fits `usize` and still exceeds `isize::MAX` — 65500x40000
/// grayscale is 2.62 GB — at which point `Vec::resize` panics with a capacity
/// overflow, and the shim's `unwind_guard!` swallows it *after* the cinfo has
/// already moved to the next state. The bound belongs here, before either
/// happens.
///
/// Upstream reports this as `JERR_OUT_OF_MEMORY` with case `8`
/// (`jmemmgr.c:364-380`, a request over `MAX_ALLOC_CHUNK`), not as
/// `JERR_IMAGE_TOO_BIG` — that one is reserved for an individual axis passing
/// `JPEG_MAX_DIMENSION` (`jcmaster.c:186-189`), which is a different failure.
fn checked_staging_span(samples_per_row: usize, height: usize, elem_size: usize) -> Option<usize> {
    samples_per_row
        .checked_mul(height)
        .and_then(|samples| samples.checked_mul(elem_size))
        .filter(|bytes| *bytes <= isize::MAX as usize)
}

/// Upstream's case number for "single allocation too large"
/// (`jmemmgr.c:364-380`). `JERR_OUT_OF_MEMORY`'s message is
/// "Insufficient memory (case %d)".
const OOM_CASE_ALLOC_TOO_LARGE: c_int = 8;
/// `jdatadst.c:285`: `jpeg_mem_dest`'s initial `OUTPUT_BUF_SIZE` allocation
/// failed — `ERREXIT1(cinfo, JERR_OUT_OF_MEMORY, 10)`.
const OOM_CASE_MEM_DEST_INITIAL: c_int = 10;
/// `jdatadst.c:146`: `empty_mem_output_buffer`'s doubling allocation failed —
/// `ERREXIT1(cinfo, JERR_OUT_OF_MEMORY, 12)`. Case 10 until 3.2.0 gave the
/// growth failure its own number.
const OOM_CASE_MEM_DEST_GROWTH: c_int = 12;
/// `jdatadst.c:140-141`: the doubling itself would overflow `size_t` —
/// `ERREXIT1(cinfo, JERR_OUT_OF_MEMORY, 13)`, new in 3.2.0.
const OOM_CASE_MEM_DEST_GROWTH_OVERFLOW: c_int = 13;

/// `JERR_OUT_OF_MEMORY` case for P4-13's 256 MiB suspended-body cap.
///
/// Deliberately outside upstream's `jmemmgr.c` range (1..=10): the cap is this
/// shim's own bound on how much of a suspending source it will buffer, not one
/// of libjpeg's allocation sites, and reusing one of their numbers would point a
/// reader at the wrong code. The message renders as
/// `Insufficient memory (case 100)`.
const OOM_CASE_SUSPENDED_BODY_CAP: c_int = 100;

/// `jmorecfg.h:158` — the parameter `JERR_IMAGE_TOO_BIG`'s `%u` slot expects
/// ("Maximum supported image dimension is %u pixels").
///
/// Unused for now: the overflow paths here report `JERR_WIDTH_OVERFLOW` or
/// `JERR_OUT_OF_MEMORY`, which is what upstream raises for them.
/// `JERR_IMAGE_TOO_BIG` is for an individual axis exceeding this limit
/// (`jcmaster.c:186-189`) — a check the shim does not yet perform, tracked
/// under P4-99's dimension validation.
#[allow(dead_code)]
const JPEG_MAX_DIMENSION: c_int = 65500;
/// "Image too wide for this implementation" — upstream's code for
/// `image_width * input_components` exceeding `JDIMENSION`
/// (`jcmaster.c:190-194`), which is a *different* failure from the
/// dimension cap `JERR_IMAGE_TOO_BIG` reports, and for a crop window outside
/// `output_width` (`jdapistd.c` `jpeg_crop_scanline`).
const JERR_WIDTH_OVERFLOW: c_int = 72;
/// "Too many color components: %d, max %d"
const JERR_COMPONENT_COUNT: c_int = 27;
#[allow(dead_code)]
/// "Unsupported marker type 0x%02x"
const JERR_UNKNOWN_MARKER: c_int = 70;

// Warning codes used by the restart-resync path (P4-97). Values verified
// against the installed C headers rather than counted out of `jerror.h` —
// that file contains `#ifdef`-duplicated `JMESSAGE` entries, so a naive scan
// is off by one. `JERR_UNKNOWN_MARKER`/`JERR_INPUT_EMPTY` above agree with the
// same compile-time check, which is what calibrates these.
/// "Corrupt JPEG data: found marker 0x%02x instead of RST%d"
const JWRN_MUST_RESYNC: c_int = 124;
/// "Corrupt JPEG data: %u extraneous bytes before marker 0x%02x"
const JWRN_EXTRANEOUS_DATA: c_int = 119;
/// "At marker 0x%02x, recovery action %d" — a trace, but `TRACEMS2` publishes
/// `msg_code`/`msg_parm` regardless of `trace_level`, so it is observable.
const JTRC_RECOVERY_ACTION: c_int = 99;
/// "Premature end of JPEG file"
const JWRN_JPEG_EOF: c_int = 123;

// Marker codes from `jpegint.h`'s `JPEG_MARKER`, needed by the resync
// decision table.
/// First marker code that is a valid JPEG marker (anything below is bogus).
const M_SOF0: c_int = 0xC0;
const M_RST0: c_int = 0xD0;
const M_RST7: c_int = 0xD7;

/// The classic error a native codec failure corresponds to: an upstream
/// `JERR_*` message code plus the single integer parameter its message
/// substitutes, when it takes one.
///
/// Mapping fidelity is uneven and deliberately marked as such — a code chosen
/// to look precise is worse than one documented as approximate:
///
/// * **Exact** — the condition and upstream's own condition are the same:
///   marker problems, buffer sizing, premature EOF, dimension limits, I/O.
/// * **Closest fit** — `CorruptData` covers entropy, scan and structural
///   corruption for which upstream has no single code (it reports some as
///   warnings and continues). `JERR_BAD_DCT_COEF` is the nearest hard error
///   for the entropy case and is used as the documented default.
///
/// Returning the pair rather than raising directly keeps this pure and unit
/// testable; [`record_native_error`] is the one caller.
fn classic_error_for(err: &libjpeg_turbo_rs::JpegError) -> (c_int, Option<c_int>) {
    use libjpeg_turbo_rs::JpegError as E;
    match err {
        // Exact: upstream reports the offending marker byte as %02x.
        E::InvalidMarker(m) | E::UnexpectedMarker(m) => (JERR_UNKNOWN_MARKER, Some(*m as c_int)),
        // Exact: "Requested features are incompatible" is upstream's answer to
        // an option or stream feature it will not handle.
        E::Unsupported(_) => (JERR_NOTIMPL, None),
        // Exact: caller-sized buffer proved too small.
        E::BufferTooSmall { .. } => (JERR_BUFFER_SIZE, None),
        // Exact: upstream substitutes the limit it enforces. The
        // `max_memory_to_use` refusal never reaches this translator — the
        // classic decode budget is enforced shim-side at
        // `jpeg_start_decompress` (P4-14), which raises
        // `JERR_NO_BACKING_STORE` directly.
        E::LimitExceeded { limit, .. } => (
            JERR_IMAGE_TOO_BIG,
            Some((*limit).min(c_int::MAX as u64) as c_int),
        ),
        // Exact: ran out of input before the stream was complete.
        E::UnexpectedEof => (JERR_INPUT_EOF, None),
        // Closest fit — see the note above.
        E::CorruptData(_) => (JERR_BAD_DCT_COEF, None),
        E::Io(_) => (JERR_FILE_READ, None),
        // `JpegError` is `#[non_exhaustive]`. A variant added later has no
        // established C parity yet, so report it as a feature this build will
        // not handle rather than guessing at a more specific code.
        _ => (JERR_NOTIMPL, None),
    }
}

/// A failure the shim has recorded and must now report through
/// `cinfo->err->error_exit`, carried as a value so that the report can be made
/// from a frame that holds no reference into the object.
///
/// P4-100: the classic entry points used to record failures in a private
/// `last_error` string that no C consumer can read, then return `FALSE`. In
/// classic libjpeg `FALSE` means *source suspension*, so a caller doing the
/// documented thing — refill the source and retry — would spin on a stream
/// that can never decode. `FALSE` is now reserved for real suspension and
/// every ordinary failure leaves through `error_exit`. `last_error` is still
/// set, because the crate's own diagnostics read it, but it is no longer the
/// *only* record of the failure.
///
/// P4-302 (#735): `error_exit` may destroy the object before it leaves.
/// Upstream's default handler calls `jpeg_destroy` and then `exit`, and a
/// custom one commonly calls `jpeg_destroy_decompress` before its `longjmp`.
/// Either frees the shim's private state while every shim frame below the
/// handler is still live, and a reference *argument* into that state or into
/// `cinfo` is protected for its whole call under Stacked and Tree Borrows:
/// freeing or writing the memory it points to is undefined behaviour even if
/// nothing reads it afterwards. So recording ([`record_classic_error`],
/// [`record_native_error`]) is a call that returns before anything is raised,
/// [`ClassicRaise::raise`] takes `cinfo` alone, and a helper that detects a
/// failure below an entry point returns it instead of raising it, so the raise
/// happens in the `extern "C"` frame, whose references are locals.
#[must_use = "a recorded failure must still be raised through `error_exit`"]
struct ClassicRaise {
    code: c_int,
    parm: Option<c_int>,
}

impl ClassicRaise {
    /// Publish the message code (and parameter) and leave through
    /// `cinfo->err->error_exit` — exactly once.
    ///
    /// Like the other `error_exit` paths, call this only once the caller's
    /// heap-owning locals are out of scope: a consumer's handler normally
    /// `longjmp`s and will not run Rust destructors. If the handler returns
    /// instead, it may have destroyed the object, so the caller must return
    /// without touching `cinfo` or its private state again.
    fn raise(self, cinfo: *mut c_void) {
        match self.parm {
            Some(p) => invoke_error_exit_parm(cinfo, self.code, p),
            None => invoke_error_exit(cinfo, self.code),
        }
    }
}

/// Record a native codec failure in `last_error` and return the code (and
/// parameter) stock libjpeg would report for it, ready to raise.
fn record_native_error(
    last_error: &mut CString,
    context: &str,
    err: &libjpeg_turbo_rs::JpegError,
) -> ClassicRaise {
    *last_error = CString::new(format!("{context}: {err}")).unwrap_or_default();
    let (code, parm): (c_int, Option<c_int>) = classic_error_for(err);
    ClassicRaise { code, parm }
}

/// [`record_native_error`] for a failure the shim detects itself, with no
/// native `JpegError` behind it (a bad call order, a missing source, an
/// unsupported configuration).
fn record_classic_error(
    last_error: &mut CString,
    context: &str,
    code: c_int,
    parm: Option<c_int>,
) -> ClassicRaise {
    *last_error = CString::new(context.to_string()).unwrap_or_default();
    ClassicRaise { code, parm }
}

/// Invoke `cinfo->err->error_exit(cinfo)` with the given `msg_code`,
/// mirroring upstream's `ERREXIT` macro family in `jerror.h`.
///
/// libjpeg's contract (libjpeg.txt §3) is that whenever the library
/// detects an unrecoverable error during a public-API call (corrupt
/// stream, bogus marker length, out-of-range parameter, …), it must
/// route through `cinfo->err->error_exit(cinfo)`. Consumers override
/// `error_exit` with a `setjmp`/`longjmp` handler so the call returns
/// control to user code rather than aborting the process.
///
/// Most consumer overrides longjmp out and never return; this helper
/// still returns cleanly if a custom handler does return (which
/// violates the libjpeg contract, but defensive code is cheap), so the
/// caller can fall through to its own error-return path.
pub(crate) fn invoke_error_exit(cinfo: *mut c_void, msg_code: c_int) {
    if cinfo.is_null() {
        return;
    }
    // SAFETY: caller guarantees `cinfo` is a valid `j_common_ptr`-shaped
    // struct whose first pointer-sized field is the `err` slot.
    unsafe {
        let err_pp: *const *mut JpegErrorMgr = cinfo as *const *mut JpegErrorMgr;
        let err_ptr: *mut JpegErrorMgr = err_pp.read();
        if err_ptr.is_null() {
            return;
        }
        // Raw place accesses, and the callback copied out first: `error_exit`
        // receives `cinfo` and reaches `err` through it (stock's formats the
        // message from it), so no reference into it is live across the call.
        (&raw mut (*err_ptr).msg_code).write(msg_code);
        let exit: Option<unsafe extern "C" fn(*mut c_void)> = (*err_ptr).error_exit;
        if let Some(exit) = exit {
            exit(cinfo);
        }
    }
}

/// `invoke_error_exit` for the upstream `ERREXIT1` family: also publishes the
/// single integer parameter the message's `%d` substitutes.
///
/// Without it `format_message` renders whatever integer happened to be left in
/// `msg_parm`, which is exactly the kind of divergence a drop-in replacement
/// must not have.
/// `ERREXIT2` — raise `msg_code` with two int parameters.
///
/// Separate from [`invoke_error_exit_parm`] rather than defaulting the second
/// slot: several upstream messages take two, and writing only `i[0]` would
/// leave `i[1]` holding whatever the caller's `msg_parm` union last contained,
/// which `format_message` would then render.
pub(crate) fn invoke_error_exit_parm2(
    cinfo: *mut c_void,
    msg_code: c_int,
    parm0: c_int,
    parm1: c_int,
) {
    if cinfo.is_null() {
        return;
    }
    // SAFETY: caller guarantees `cinfo` points at a `j_common_ptr`-shaped
    // struct whose first pointer-sized field is the `err` slot. Only that
    // field is read, so this is valid even when the caller's object is
    // smaller than a full mirror — which is exactly when it is used.
    unsafe {
        let err_pp: *const *mut JpegErrorMgr = cinfo as *const *mut JpegErrorMgr;
        let err_ptr: *mut JpegErrorMgr = err_pp.read();
        if !err_ptr.is_null() {
            let width: usize = std::mem::size_of::<c_int>();
            let first: [u8; std::mem::size_of::<c_int>()] = parm0.to_ne_bytes();
            let second: [u8; std::mem::size_of::<c_int>()] = parm1.to_ne_bytes();
            // Raw writes: `err` is caller-owned and `error_exit` may inspect
            // it, so no Rust reference may be live across the call below.
            let parm: *mut u8 = std::ptr::addr_of_mut!((*err_ptr).msg_parm) as *mut u8;
            std::ptr::copy_nonoverlapping(first.as_ptr(), parm, width);
            std::ptr::copy_nonoverlapping(second.as_ptr(), parm.add(width), width);
        }
    }
    invoke_error_exit(cinfo, msg_code);
}

pub(crate) fn invoke_error_exit_parm(cinfo: *mut c_void, msg_code: c_int, parm0: c_int) {
    if cinfo.is_null() {
        return;
    }
    // SAFETY: caller guarantees `cinfo` is a valid `j_common_ptr`-shaped
    // struct whose first pointer-sized field is the `err` slot.
    unsafe {
        let err_pp: *const *mut JpegErrorMgr = cinfo as *const *mut JpegErrorMgr;
        let err_ptr: *mut JpegErrorMgr = err_pp.read();
        if !err_ptr.is_null() {
            let err: &mut JpegErrorMgr = &mut *err_ptr;
            // `msg_parm` is the C union's raw bytes; `i[0]` is its first int.
            let bytes: [u8; std::mem::size_of::<c_int>()] = parm0.to_ne_bytes();
            err.msg_parm[..bytes.len()].copy_from_slice(&bytes);
        }
    }
    invoke_error_exit(cinfo, msg_code);
}

unsafe extern "C" fn default_format_message(cinfo: *mut c_void, buffer: *mut u8) {
    if buffer.is_null() {
        return;
    }
    // Mirror libjpeg-turbo's jerror.c::format_message: look up the
    // message text by `msg_code` in the per-cinfo `jpeg_message_table`
    // or `addon_message_table`, then substitute parameters from
    // `msg_parm` using printf-style format specifiers.
    //
    // Upstream contract (jerror.c:178-196): if the first `%X` in the
    // message is `%s`, the *only* parameter is `err->msg_parm.s`
    // (the string union arm). Otherwise, parameters come from
    // `err->msg_parm.i[0..7]` (eight ints). Mixing the two in one
    // message is not supported by upstream and we follow suit.
    let mut msgtext: *const u8 = std::ptr::null();
    let mut msg_parm_bytes: [u8; JMSG_STR_PARM_MAX] = [0u8; JMSG_STR_PARM_MAX];
    let mut have_err: bool = false;
    if !cinfo.is_null() {
        unsafe {
            let err_pp: *const *mut JpegErrorMgr = cinfo as *const *mut JpegErrorMgr;
            let err_ptr: *mut JpegErrorMgr = err_pp.read();
            if !err_ptr.is_null() {
                have_err = true;
                // Read every field through raw pointers rather than binding a
                // `&JpegErrorMgr`. The fallback below writes `msg_parm` back
                // into the caller's manager, and holding a shared reference
                // across that write — then reading through it again — is an
                // aliasing violation, non-`UnsafeCell` fields being immutable
                // for the life of a `&T`.
                let msg_table: *const *const u8 =
                    std::ptr::addr_of!((*err_ptr).jpeg_message_table).read();
                let addon_table: *const *const u8 =
                    std::ptr::addr_of!((*err_ptr).addon_message_table).read();
                let last_jpeg: c_int = std::ptr::addr_of!((*err_ptr).last_jpeg_message).read();
                let first_addon: c_int = std::ptr::addr_of!((*err_ptr).first_addon_message).read();
                let last_addon: c_int = std::ptr::addr_of!((*err_ptr).last_addon_message).read();
                let code: c_int = std::ptr::addr_of!((*err_ptr).msg_code).read();
                msg_parm_bytes = std::ptr::addr_of!((*err_ptr).msg_parm).read();

                if code > 0 && !msg_table.is_null() && code <= last_jpeg {
                    msgtext = msg_table.add(code as usize).read();
                } else if !addon_table.is_null() && code >= first_addon && code <= last_addon {
                    let idx: c_int = code - first_addon;
                    msgtext = addon_table.add(idx as usize).read();
                }

                // Upstream's fallback, ported exactly (`jerror.c:173-175`):
                //
                //     if (msgtext == NULL) {
                //       err->msg_parm.i[0] = msg_code;
                //       msgtext = err->jpeg_message_table[0];
                //     }
                //
                // Entry 0 is "Bogus message code %d", so an unknown code
                // reports *which* code it was. We previously substituted a
                // fixed `libjpeg-turbo-rs: bogus message code` string that
                // dropped the number — the one piece of information the
                // message exists to carry. Found by the whole-table
                // cross-check added with P4-146, which compares index 0 like
                // any other entry.
                if msgtext.is_null() && !msg_table.is_null() {
                    let parm_bytes: [u8; 4] = code.to_ne_bytes();
                    msg_parm_bytes[..4].copy_from_slice(&parm_bytes);
                    // Upstream writes the code into the *caller's* error
                    // manager, not a local copy, and a consumer may inspect
                    // `err->msg_parm.i[0]` after `format_message` returns.
                    // Updating only our snapshot would render the right text
                    // over diverged public state.
                    let parm_slot: *mut u8 = std::ptr::addr_of_mut!((*err_ptr).msg_parm).cast();
                    std::ptr::copy_nonoverlapping(parm_bytes.as_ptr(), parm_slot, 4);
                    msgtext = msg_table.read();
                }
            }
        }
    }

    // Resolve msgtext to a byte slice WITHOUT the trailing NUL.
    let format_bytes: &[u8] = if !msgtext.is_null() {
        // SAFETY: msgtext came from one of the message tables, both of
        // which contain `'static` NUL-terminated byte strings.
        unsafe {
            let mut len: usize = 0;
            while *msgtext.add(len) != 0 {
                len += 1;
            }
            std::slice::from_raw_parts(msgtext, len)
        }
    } else {
        // Reached only when there is no message table at all — a caller that
        // built its own `jpeg_error_mgr` without going through
        // `jpeg_std_error`. Upstream would dereference a null table here; we
        // say something instead.
        b"libjpeg-turbo-rs: bogus message code"
    };

    // Reinterpret the msg_parm bytes as the C union view.
    // Note: the `i` arm is `c_int[8]` = 32 bytes (LP64) / 32 bytes (LLP64).
    // Reading as native-endian via byte copy is correct for both alignments
    // because we made a stack copy (msg_parm_bytes) to a 4-byte-aligned
    // location; if a future caller proves otherwise, switch to byte-wise
    // assembly.
    let int_args: [c_int; 8] = if have_err {
        let mut ints: [c_int; 8] = [0; 8];
        for (i, slot) in ints.iter_mut().enumerate() {
            let off = i * std::mem::size_of::<c_int>();
            if off + std::mem::size_of::<c_int>() <= JMSG_STR_PARM_MAX {
                let mut b: [u8; 4] = [0; 4];
                b.copy_from_slice(&msg_parm_bytes[off..off + 4]);
                *slot = c_int::from_ne_bytes(b);
            }
        }
        ints
    } else {
        [0; 8]
    };
    let string_arg: &[u8] = {
        // The `s` arm is a NUL-terminated char[JMSG_STR_PARM_MAX].
        let nul: usize = msg_parm_bytes
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(JMSG_STR_PARM_MAX);
        // SAFETY-equivalent: stack copy is local, slice is in-bounds.
        // We have to allocate to escape the stack-local — caller of this
        // helper consumes a slice with no lifetime tied to msg_parm_bytes.
        // We'll route through a shared buffer via the caller's stack.
        unsafe { std::slice::from_raw_parts(msg_parm_bytes.as_ptr(), nul) }
    };

    // Decide string-mode vs int-mode by scanning for the first `%X` in
    // the message, matching jerror.c:181-186.
    let mut is_string: bool = false;
    let mut i: usize = 0;
    while i < format_bytes.len() {
        if format_bytes[i] == b'%' && i + 1 < format_bytes.len() {
            if format_bytes[i + 1] == b's' {
                is_string = true;
            }
            break;
        }
        i += 1;
    }

    // Format into a stack buffer sized to JMSG_LENGTH_MAX (matches the
    // C contract: caller passes a buffer of at least JMSG_LENGTH_MAX
    // bytes, and snprintf truncates to fit).
    let mut out: [u8; JMSG_LENGTH_MAX] = [0u8; JMSG_LENGTH_MAX];
    let written: usize = if is_string {
        // String-mode: msg_parm.s is the only argument. Bind a single-
        // element slice so the parser walks args by index just like
        // int-mode.
        snprintf_jpeg(&mut out, format_bytes, Some(string_arg), &[])
    } else {
        snprintf_jpeg(&mut out, format_bytes, None, &int_args)
    };

    // Copy to caller's buffer (caller-allocated, must be ≥ JMSG_LENGTH_MAX).
    // Always NUL-terminate.
    let copy_len: usize = (written + 1).min(JMSG_LENGTH_MAX);
    unsafe {
        std::ptr::copy_nonoverlapping(out.as_ptr(), buffer, copy_len);
        // Belt-and-braces NUL terminator at the end.
        if copy_len > 0 {
            *buffer.add(copy_len - 1) = 0;
        }
    }
}

/// Minimal printf-style formatter covering the specifiers libjpeg-turbo's
/// jerror.h actually uses (`%s %d %u %x %X %c %02d %3d %4u %02x %04x %%`).
///
/// Returns the number of bytes written to `out` (not including any
/// trailing NUL). The output is truncated at `out.len() - 1` to leave
/// room for a NUL the caller will write.
///
/// `string_arg` is the single string parameter when format contains
/// `%s`; `int_args` are consumed positionally for non-string specifiers.
/// Mixing `%s` with integer specifiers is not supported (matches the
/// jerror.c contract).
/// Render `value` into `scratch` in the given radix, returning the written
/// slice. No allocation: see the note at its call site — this runs on the
/// out-of-memory path, where allocating to describe the failure would abort.
///
/// `value` arrives widened to `i64` so the unsigned specifiers can pass a
/// full `c_uint` without wrapping negative.
fn format_int(scratch: &mut [u8; 20], value: i64, radix: u32, upper: bool) -> &[u8] {
    const DIGITS_LOWER: &[u8; 16] = b"0123456789abcdef";
    const DIGITS_UPPER: &[u8; 16] = b"0123456789ABCDEF";
    let digits: &[u8; 16] = if upper { DIGITS_UPPER } else { DIGITS_LOWER };

    let negative: bool = value < 0;
    // `unsigned_abs` rather than `-value`: `i64::MIN` has no positive
    // counterpart and negating it would overflow.
    let mut magnitude: u64 = value.unsigned_abs();

    // Fill from the end, then return the tail.
    let mut cursor: usize = scratch.len();
    loop {
        cursor -= 1;
        scratch[cursor] = digits[(magnitude % radix as u64) as usize];
        magnitude /= radix as u64;
        if magnitude == 0 {
            break;
        }
    }
    if negative {
        cursor -= 1;
        scratch[cursor] = b'-';
    }
    &scratch[cursor..]
}

fn snprintf_jpeg(
    out: &mut [u8],
    format: &[u8],
    string_arg: Option<&[u8]>,
    int_args: &[c_int],
) -> usize {
    let cap_excl_nul: usize = out.len().saturating_sub(1);
    let mut written: usize = 0;
    let mut int_idx: usize = 0;
    let mut i: usize = 0;

    let push = |out: &mut [u8], written: &mut usize, b: u8| {
        if *written < cap_excl_nul {
            out[*written] = b;
            *written += 1;
        }
    };
    let push_bytes = |out: &mut [u8], written: &mut usize, bytes: &[u8]| {
        for &b in bytes {
            push(out, written, b);
        }
    };

    while i < format.len() {
        let b: u8 = format[i];
        if b != b'%' {
            push(out, &mut written, b);
            i += 1;
            continue;
        }
        i += 1;
        if i >= format.len() {
            // Trailing `%` — emit literally.
            push(out, &mut written, b'%');
            break;
        }
        if format[i] == b'%' {
            push(out, &mut written, b'%');
            i += 1;
            continue;
        }
        // Optional flag chars. We honour `0` (zero-pad); silently
        // accept-and-ignore the rest because jerror.h doesn't use them.
        let mut flag_zero: bool = false;
        while i < format.len() {
            match format[i] {
                b'0' => {
                    flag_zero = true;
                    i += 1;
                }
                b'-' | b'+' | b' ' | b'#' => {
                    i += 1;
                }
                _ => break,
            }
        }
        // Optional width.
        let mut width: usize = 0;
        while i < format.len() && format[i].is_ascii_digit() {
            width = width * 10 + (format[i] - b'0') as usize;
            i += 1;
        }
        if i >= format.len() {
            break;
        }
        let spec: u8 = format[i];
        i += 1;
        // Allocation-free, deliberately. This runs inside an `extern "C"`
        // callback, and the message most likely to need formatting is
        // `JERR_OUT_OF_MEMORY` — raised precisely when the allocator has
        // already failed. `to_string()`/`format!()` here would allocate on
        // that path and abort the process instead of letting the caller
        // report or `longjmp`. Upstream's `format_message` writes into the
        // caller's buffer and allocates nothing; so does this.
        //
        // 20 bytes covers the widest decimal `c_int` ("-2147483648" is 11)
        // and any 32-bit hex.
        let mut scratch: [u8; 20] = [0u8; 20];
        let formatted: &[u8] = match spec {
            b's' => string_arg.unwrap_or(&[]),
            b'd' | b'i' => {
                let v: c_int = int_args.get(int_idx).copied().unwrap_or(0);
                int_idx += 1;
                format_int(&mut scratch, v as i64, 10, false)
            }
            b'u' => {
                let v: c_int = int_args.get(int_idx).copied().unwrap_or(0);
                int_idx += 1;
                format_int(&mut scratch, (v as c_uint) as i64, 10, false)
            }
            b'x' => {
                let v: c_int = int_args.get(int_idx).copied().unwrap_or(0);
                int_idx += 1;
                format_int(&mut scratch, (v as c_uint) as i64, 16, false)
            }
            b'X' => {
                let v: c_int = int_args.get(int_idx).copied().unwrap_or(0);
                int_idx += 1;
                format_int(&mut scratch, (v as c_uint) as i64, 16, true)
            }
            b'c' => {
                let v: c_int = int_args.get(int_idx).copied().unwrap_or(0);
                int_idx += 1;
                scratch[0] = (v & 0xFF) as u8;
                &scratch[..1]
            }
            other => {
                // Unrecognised specifier — emit raw `%X` so the caller
                // can spot the mismatch.
                push(out, &mut written, b'%');
                push(out, &mut written, other);
                continue;
            }
        };
        // Apply width / zero-padding (right-justified only — `-` flag
        // is parsed but ignored; jerror.h never uses it).
        if formatted.len() < width {
            let pad: u8 = if flag_zero { b'0' } else { b' ' };
            for _ in 0..(width - formatted.len()) {
                push(out, &mut written, pad);
            }
        }
        push_bytes(out, &mut written, formatted);
    }
    written
}

unsafe extern "C" fn default_reset_error_mgr(cinfo: *mut c_void) {
    unsafe {
        if let Some(c) = cinfo_mut(cinfo) {
            if !c.err.is_null() {
                let err: &mut JpegErrorMgr = &mut *c.err;
                err.msg_code = 0;
                err.num_warnings = 0;
            }
        }
    }
}

/// `jpeg_std_error(err: *mut jpeg_error_mgr) -> *mut jpeg_error_mgr`.
///
/// Populates the error manager struct with the default callbacks and
/// returns the same pointer so the common idiom
/// `cinfo.err = jpeg_std_error(&err);` works as expected.
///
/// # Safety
///
/// C ABI entry point. `err` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_std_error(err: *mut JpegErrorMgr) -> *mut JpegErrorMgr {
    crate::unwind_guard!(std::ptr::null_mut(), {
        if err.is_null() {
            return std::ptr::null_mut();
        }
        // SAFETY: caller must ensure `err` points to a writable JpegErrorMgr.
        unsafe {
            let e: &mut JpegErrorMgr = &mut *err;
            e.error_exit = Some(default_error_exit);
            e.emit_message = Some(default_emit_message);
            e.output_message = Some(default_output_message);
            e.format_message = Some(default_format_message);
            e.reset_error_mgr = Some(default_reset_error_mgr);
            e.msg_code = 0;
            e.msg_parm = [0u8; JMSG_STR_PARM_MAX];
            e.trace_level = 0;
            e.num_warnings = 0;
            // P4-146 (#518): this was `null()`, so `default_format_message`
            // always took its "bogus message code" fallback and *every*
            // classic error rendered as that string for a C consumer calling
            // `format_message` or `output_message` — the standard error path.
            e.jpeg_message_table = crate::message_table::message_table_ptr();
            e.last_jpeg_message = crate::message_table::last_jpeg_message();
            e.addon_message_table = std::ptr::null();
            e.first_addon_message = 0;
            e.last_addon_message = 0;
        }
        err
    })
}

// ---------------------------------------------------------------------------
// `jpeg_CreateDecompress` + `jpeg_destroy_decompress` — subtask #3.
// ---------------------------------------------------------------------------

/// Upstream's create-time ABI guards (`jdapimin.c` / `jcapimin.c`), shared by
/// both entry points because the contract is identical and the order matters.
///
/// Returns `false` when the caller's declaration was rejected, in which case an
/// error has already been raised and **nothing beyond `mem` may be written**.
///
/// Three details are load-bearing, and all three were measured from a real
/// libjpeg by `examples/create_abi_guards_oracle.c` rather than read off the
/// source:
///
/// 1. `mem` is nulled *first*, before either check, so `jpeg_destroy_*` is
///    safe on a rejected object — the caller's error handler usually calls it.
/// 2. The version check wins when both are wrong.
/// 3. Both are `ERREXIT2`, and parameter order is (library's value, caller's).
///
/// Everything here goes through raw field projections. The caller may have
/// allocated only `struct_size` bytes, so forming a reference to the full
/// mirror — which is what this function exists to prevent — would itself be
/// undefined before the size has been checked.
fn create_abi_guards_pass(
    cinfo: *mut c_void,
    version: c_int,
    struct_size: usize,
    expected_size: usize,
    mem_offset: usize,
) -> bool {
    // SAFETY: `cinfo` is non-null and the `mem` slot lies within the
    // `jpeg_common_fields` prefix that every caller allocates, whatever ABI
    // it was compiled against.
    unsafe {
        let mem_slot: *mut *mut c_void = (cinfo as *mut u8).add(mem_offset) as *mut *mut c_void;
        mem_slot.write(std::ptr::null_mut());
    }

    if version != JPEG_LIB_VERSION_IMPLEMENTED {
        invoke_error_exit_parm2(
            cinfo,
            JERR_BAD_LIB_VERSION,
            JPEG_LIB_VERSION_IMPLEMENTED,
            version,
        );
        return false;
    }
    if struct_size != expected_size {
        invoke_error_exit_parm2(
            cinfo,
            JERR_BAD_STRUCT_SIZE,
            expected_size as c_int,
            struct_size as c_int,
        );
        return false;
    }
    true
}

/// Zero the public struct while leaving the `err` and `client_data` slots
/// exactly as the caller left them.
///
/// Upstream copies both into locals, `memset`s, and copies them back. Doing
/// that in Rust would *load* `client_data` as an initialized pointer — and the
/// standard idiom leaves it indeterminate: stock `djpeg` puts
/// `jpeg_decompress_struct` on the stack and sets only `err`
/// (`djpeg.c:573-589`), which is why upstream's own comment says the
/// application "may have set client_data" and warns that "tools like Purify
/// may complain here". C tolerates reading that; Rust does not — a typed load
/// of uninitialized memory is undefined however the value is used afterwards.
///
/// So this zeroes *around* the two slots and never reads either. The observable
/// result is upstream's: both survive, everything else is cleared.
///
/// **Strictness posture (P4-149, resolved for create).** Preserving means that
/// when the caller never set `client_data`, the slot stays uninitialized —
/// which is exactly what upstream leaves too. Under a *deep* reading of
/// reference validity, holding `&mut JpegDecompressPublic` over a struct with
/// an uninitialized field would itself be invalid. Whether that reading
/// applies on reference creation is unsettled in the UCG, so `jpeg_Create*`
/// no longer poses the question: both write every default through raw field
/// projections and never form a reference over the caller's struct.
/// `create_never_loads_an_uninitialized_client_data` exercises exactly this
/// shape under Miri. Nulling the slot instead is *not* a fix: it silently
/// drops a pointer the application attached, which is the defect this
/// preservation was added to correct. Entry points *after* create still form
/// mirror references while `client_data` may remain uninitialized — that
/// residue is P4-69's sweep, not this helper's concern.
///
/// # Safety
///
/// `base` must be valid for writes of `size` bytes, and both slots must lie
/// within it with `err_off < client_off`.
unsafe fn zero_public_struct_preserving_err_and_client_data(
    base: *mut u8,
    size: usize,
    err_off: usize,
    client_off: usize,
) {
    let word: usize = std::mem::size_of::<*mut c_void>();
    debug_assert!(err_off + word <= client_off);
    debug_assert!(client_off + word <= size);
    // SAFETY: every range below is inside `base[..size]` by the assertions
    // above, and all of the fields they cover are plain data.
    unsafe {
        std::ptr::write_bytes(base, 0, err_off);
        std::ptr::write_bytes(base.add(err_off + word), 0, client_off - (err_off + word));
        std::ptr::write_bytes(base.add(client_off + word), 0, size - (client_off + word));
    }
}

/// Byte offset of `mem` in the `jpeg_common_fields` prefix both public structs
/// begin with. Asserted equal for the two mirrors by the ungated `const _`
/// below (and by the `common_mem_offset_is_shared` unit test), because the
/// generic `jpeg_destroy` / `jpeg_abort` entry points must read it before they
/// know which one they have.
const COMMON_MEM_OFFSET: usize = std::mem::offset_of!(JpegDecompressPublic, mem);

/// Byte offset of `is_decompressor` in the `jpeg_common_fields` prefix: the
/// flag `jpeg_abort`, `jpeg_destroy` and the memory manager's `alloc_sarray`
/// precision probe read to learn which mirror a `j_common_ptr` really is.
///
/// The prefix is four pointers and then the flag (`jpeglib.h:318-324`), so this
/// is 32 on a 64-bit target and 16 on a 32-bit one. It was a literal 32 until
/// P4-196 (#616): on 32-bit targets that byte is `image_height` in both
/// mirrors, and the teardown dispatched on the image height.
pub(crate) const COMMON_IS_DECOMPRESSOR_OFFSET: usize =
    std::mem::offset_of!(JpegDecompressPublic, is_decompressor);

// The two `COMMON_*` offsets above are read before the shim knows which mirror
// it has, so both mirrors must agree on them — at every pointer width. The
// tables further down pin absolute LP64 values and are gated on
// `all(target_pointer_width = "64", not(windows))`; these are not gated,
// because a 32-bit target is exactly where a hard-coded 64-bit offset goes
// wrong, and on Windows x64 they are the only pins of these two offsets that
// compile.
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(COMMON_MEM_OFFSET == offset_of!(JpegCompressPublic, mem));
    assert!(COMMON_IS_DECOMPRESSOR_OFFSET == offset_of!(JpegCompressPublic, is_decompressor));
    // `err`, `mem`, `progress`, `client_data`, then the flag.
    assert!(COMMON_MEM_OFFSET == size_of::<*mut c_void>());
    assert!(COMMON_IS_DECOMPRESSOR_OFFSET == 4 * size_of::<*mut c_void>());
};

/// Reads the `mem` slot without forming a reference to the whole struct.
///
/// `jpeg_destroy_*` runs on objects that were never successfully created —
/// a caller's error handler almost always calls it after the create-time ABI
/// guards reject a declaration. Such an object still holds whatever the
/// caller's allocation contained, and may be *smaller* than this shim's
/// mirror, so neither its contents nor its extent can be trusted. `mem` is
/// the one field `jpeg_Create*` writes before validating (see
/// [`create_abi_guards_pass`]), which is what makes it the only safe thing to
/// test — and it is exactly why upstream's `jpeg_destroy` gates everything on
/// it (`jcomapi.c`).
fn common_mem_is_null(cinfo: *mut c_void, mem_offset: usize) -> bool {
    if cinfo.is_null() {
        return true;
    }
    // SAFETY: the `mem` slot lies inside the `jpeg_common_fields` prefix that
    // every caller allocates, whatever ABI it compiled against.
    unsafe {
        let slot: *const *mut c_void = (cinfo as *const u8).add(mem_offset) as *const *mut c_void;
        slot.read().is_null()
    }
}

/// `jpeg_CreateDecompress(cinfo, version, structsize)`.
///
/// The `jpeg_create_decompress(cinfo)` macro expands to this function
/// with `version = JPEG_LIB_VERSION` and `structsize = sizeof(*cinfo)`.
///
/// Populates the caller-allocated `jpeg_decompress_struct` with libjpeg's
/// standard defaults (as implemented by `default_decompress_parms` in
/// `references/libjpeg-turbo/src/jdapimin.c`) and installs the private
/// Rust-side state behind `master`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_CreateDecompress(
    cinfo: *mut c_void,
    version: c_int,
    struct_size: usize,
) {
    crate::unwind_guard!((), {
        if cinfo.is_null() {
            return;
        }
        // P4-110: validate *before* writing the caller's object. This shim
        // used to ignore both parameters and write its full mirror, so a
        // caller declaring a smaller struct had memory written past the end of
        // its allocation — the item's P0. Measured against a real libjpeg:
        // `capi_create_abi_guards.rs` compares every case with C.
        if !create_abi_guards_pass(
            cinfo,
            version,
            struct_size,
            std::mem::size_of::<JpegDecompressPublic>(),
            std::mem::offset_of!(JpegDecompressPublic, mem),
        ) {
            return;
        }

        // Past the guards the declared size matches the mirror exactly — but
        // no reference to the whole struct is formed even so. Upstream's
        // contract preserves `client_data` exactly as the caller left it, and
        // the standard idiom leaves it *uninitialized* (stock `djpeg` sets only
        // `err`; upstream's own comment says the application "may have set
        // client_data"). Under a deep reading of reference validity a
        // `&mut JpegDecompressPublic` over such an object would itself be
        // invalid — unsettled in the UCG, settled here by not forming one:
        // every default below goes through a raw field projection (P4-149).
        let p: *mut JpegDecompressPublic = cinfo.cast();

        // Upstream zeroes the entire struct and restores the two fields the
        // application owns (`jdapimin.c`: "the application has already set the
        // err pointer, and may have set client_data"). Zeroing matters on its
        // own: the writes below name most fields but not all, and a caller
        // reusing a stack object would otherwise see stale values in whatever
        // this function forgets.
        // SAFETY: the guards established the caller's object covers exactly
        // this many valid, aligned bytes; every byte cleared is plain data for
        // which all-zero is a valid value, and neither preserved slot is read.
        unsafe {
            zero_public_struct_preserving_err_and_client_data(
                cinfo as *mut u8,
                std::mem::size_of::<JpegDecompressPublic>(),
                std::mem::offset_of!(JpegDecompressPublic, err),
                std::mem::offset_of!(JpegDecompressPublic, client_data),
            );
        }

        // SAFETY: `p` covers the whole mirror per the create guards; each
        // write targets a distinct plain-data field through a raw projection,
        // so no reference over the struct (and its possibly-uninitialized
        // `client_data`) ever exists. Field set and values are unchanged from
        // the `&mut`-based version this replaced.
        unsafe {
            // Wire up the memory-manager vtable so libjpeg callers can invoke
            // `(*cinfo->mem->alloc_small)(...)` from the very first line of
            // their main loops (e.g. wrppm.c output init).
            (&raw mut (*p).mem).write(memmgr::create_memory_mgr() as *mut c_void);
            (&raw mut (*p).progress).write(std::ptr::null_mut());
            (&raw mut (*p).is_decompressor).write(1);
            (&raw mut (*p).global_state).write(DSTATE_START);

            (&raw mut (*p).src).write(std::ptr::null_mut());

            (&raw mut (*p).image_width).write(0);
            (&raw mut (*p).image_height).write(0);
            (&raw mut (*p).num_components).write(0);
            (&raw mut (*p).jpeg_color_space).write(JCS_UNKNOWN);

            // Output-side decompression defaults (match
            // `default_decompress_parms`, `jdapimin.c:137`).
            (&raw mut (*p).out_color_space).write(JCS_UNKNOWN);
            (&raw mut (*p).scale_num).write(1);
            (&raw mut (*p).scale_denom).write(1);
            (&raw mut (*p).output_gamma).write(1.0);
            (&raw mut (*p).buffered_image).write(0);
            (&raw mut (*p).raw_data_out).write(0);
            (&raw mut (*p).dct_method).write(0); // JDCT_ISLOW
            (&raw mut (*p).do_fancy_upsampling).write(1);
            (&raw mut (*p).do_block_smoothing).write(1);
            (&raw mut (*p).quantize_colors).write(0);
            (&raw mut (*p).dither_mode).write(2); // JDITHER_FS
            (&raw mut (*p).two_pass_quantize).write(1);
            (&raw mut (*p).desired_number_of_colors).write(256);
            (&raw mut (*p).enable_1pass_quant).write(0);
            (&raw mut (*p).enable_external_quant).write(0);
            (&raw mut (*p).enable_2pass_quant).write(0);

            (&raw mut (*p).output_width).write(0);
            (&raw mut (*p).output_height).write(0);
            (&raw mut (*p).out_color_components).write(0);
            (&raw mut (*p).output_components).write(0);
            (&raw mut (*p).rec_outbuf_height).write(1);

            (&raw mut (*p).actual_number_of_colors).write(0);
            (&raw mut (*p).colormap).write(std::ptr::null_mut());

            (&raw mut (*p).output_scanline).write(0);
            (&raw mut (*p).input_scan_number).write(0);
            (&raw mut (*p).input_iMCU_row).write(0);
            (&raw mut (*p).output_scan_number).write(0);
            (&raw mut (*p).output_iMCU_row).write(0);

            (&raw mut (*p).coef_bits).write(std::ptr::null_mut());

            (&raw mut (*p).quant_tbl_ptrs).write([std::ptr::null_mut(); NUM_QUANT_TBLS]);
            (&raw mut (*p).dc_huff_tbl_ptrs).write([std::ptr::null_mut(); NUM_HUFF_TBLS]);
            (&raw mut (*p).ac_huff_tbl_ptrs).write([std::ptr::null_mut(); NUM_HUFF_TBLS]);

            (&raw mut (*p).data_precision).write(8);
            (&raw mut (*p).comp_info).write(std::ptr::null_mut());
            (&raw mut (*p).is_baseline).write(0);
            (&raw mut (*p).progressive_mode).write(0);
            (&raw mut (*p).arith_code).write(0);

            (&raw mut (*p).arith_dc_L).write([0u8; NUM_ARITH_TBLS]);
            (&raw mut (*p).arith_dc_U).write([1u8; NUM_ARITH_TBLS]);
            (&raw mut (*p).arith_ac_K).write([5u8; NUM_ARITH_TBLS]);

            (&raw mut (*p).restart_interval).write(0);

            (&raw mut (*p).saw_JFIF_marker).write(0);
            (&raw mut (*p).JFIF_major_version).write(1);
            (&raw mut (*p).JFIF_minor_version).write(1);
            (&raw mut (*p).density_unit).write(0);
            (&raw mut (*p).X_density).write(1);
            (&raw mut (*p).Y_density).write(1);
            (&raw mut (*p).saw_Adobe_marker).write(0);
            (&raw mut (*p).Adobe_transform).write(0);

            (&raw mut (*p).CCIR601_sampling).write(0);

            (&raw mut (*p).marker_list).write(std::ptr::null_mut());

            (&raw mut (*p).max_h_samp_factor).write(0);
            (&raw mut (*p).max_v_samp_factor).write(0);
            (&raw mut (*p).min_DCT_h_scaled_size).write(0);
            (&raw mut (*p).min_DCT_v_scaled_size).write(0);
            (&raw mut (*p).total_iMCU_rows).write(0);

            (&raw mut (*p).sample_range_limit).write(std::ptr::null_mut());

            (&raw mut (*p).comps_in_scan).write(0);
            (&raw mut (*p).cur_comp_info).write([std::ptr::null_mut(); MAX_COMPS_IN_SCAN]);
            (&raw mut (*p).MCUs_per_row).write(0);
            (&raw mut (*p).MCU_rows_in_scan).write(0);
            (&raw mut (*p).blocks_in_MCU).write(0);
            (&raw mut (*p).MCU_membership).write([0; D_MAX_BLOCKS_IN_MCU]);

            (&raw mut (*p).Ss).write(0);
            (&raw mut (*p).Se).write(0);
            (&raw mut (*p).Ah).write(0);
            (&raw mut (*p).Al).write(0);

            (&raw mut (*p).block_size).write(8); // DCTSIZE for lossy mode
            (&raw mut (*p).natural_order).write(std::ptr::null());
            (&raw mut (*p).lim_Se).write(63); // DCTSIZE2 - 1

            (&raw mut (*p).unread_marker).write(0);

            (&raw mut (*p).master).write(std::ptr::null_mut());
            (&raw mut (*p).main_controller).write(std::ptr::null_mut());
            (&raw mut (*p).coef).write(std::ptr::null_mut());
            (&raw mut (*p).post).write(std::ptr::null_mut());
            (&raw mut (*p).inputctl).write(std::ptr::null_mut());
            (&raw mut (*p).marker).write(std::ptr::null_mut());
            (&raw mut (*p).entropy).write(std::ptr::null_mut());
            (&raw mut (*p).idct).write(std::ptr::null_mut());
            (&raw mut (*p).upsample).write(std::ptr::null_mut());
            (&raw mut (*p).cconvert).write(std::ptr::null_mut());
            (&raw mut (*p).cquantize).write(std::ptr::null_mut());
        }

        // Install the Rust-side private state behind `master`.
        decompress_private_insert(cinfo, Box::default());
    })
}

/// `jpeg_destroy_decompress(cinfo)` — free the Rust-side private state.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_destroy_decompress(cinfo: *mut c_void) {
    crate::unwind_guard!((), {
        // Same reasoning as `jpeg_destroy_compress`: an object whose `mem` is
        // null was never created (or has already been destroyed), so its
        // contents and even its extent are untrustworthy — a create rejected
        // by the P4-110 guards leaves the caller's smaller object exactly as
        // it was. Forming a reference to the full mirror below would be
        // undefined for such a caller.
        if common_mem_is_null(cinfo, std::mem::offset_of!(JpegDecompressPublic, mem)) {
            return;
        }
        // Release the private state — the 12/16-bit decoded state lives
        // inside it and goes with the box.
        let _dropped: Option<Box<DecompressPrivate>> = decompress_private_remove(cinfo);
        if let Some(c) = unsafe { cinfo_mut(cinfo) } {
            // Release the memory manager and every pool it owns before
            // nulling the slot; this mirrors `self_destruct` in jmemmgr.c.
            if !c.mem.is_null() {
                // SAFETY: `c.mem` was produced by `memmgr::create_memory_mgr`
                // in `jpeg_CreateDecompress` and has not been freed.
                unsafe {
                    memmgr::destroy_memory_mgr(c.mem as *mut memmgr::JpegMemoryMgr);
                }
                c.mem = std::ptr::null_mut();
            }
            c.src = std::ptr::null_mut();
            c.global_state = 0;
        }
    })
}

// ---------------------------------------------------------------------------
// `jpeg_stdio_src` / `jpeg_mem_src` — subtask #4.
// ---------------------------------------------------------------------------

// Empty source-manager callbacks. Our decode path uses the byte slice
// directly instead of stepping through the callback FSM, so these can
// safely be stubs. If a consumer does invoke them (e.g. to fill/skip),
// we keep `bytes_in_buffer`/`next_input_byte` consistent.
unsafe extern "C" fn noop_init_source(_cinfo: *mut c_void) {}

/// Which shim family installed the source manager — see
/// `DecompressPrivate::source_mgr_kind`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ShimSourceKind {
    Mem,
    Stdio,
}

/// Stock's `INPUT_BUF_SIZE` (`jdatasrc.c`): the stdio source's permanent
/// read buffer size, and the drain's chunk size.
const STDIO_INPUT_BUF_SIZE: usize = 4096;

/// The stdio manager's identity callback (upstream compares `init_source`
/// to decide whether an installed manager is its own — `jdatasrc.c`; the
/// mem and stdio families are foreign to each other, m5/m6 in the P4-109
/// oracle). The body resets the start-of-file flag, which also keeps the
/// two no-op-shaped functions from being folded to one address.
unsafe extern "C" fn stdio_init_source(cinfo: *mut c_void) {
    let pp: *mut DecompressPrivate = decompress_private_raw(cinfo) as *mut DecompressPrivate;
    if !pp.is_null() {
        // SAFETY: raw place write; no `&mut DecompressPrivate` is formed in
        // an ABI-visible callback (an outer shim frame may hold one).
        unsafe { (*pp).stdio_start_of_file = true };
    }
}

/// `fill_input_buffer` for the stdio source, mirroring stock's
/// `fill_input_buffer` (`jdatasrc.c:100-122`): serve the drain's saved
/// post-EOI remainder first — those bytes were already read from the
/// stream and sit logically before anything `fread` would return next —
/// then one `fread` chunk through the caller's `FILE *` into the permanent
/// `stdio_fill_backing` buffer (address-stable for the handle's life, as
/// stock's `JPOOL_PERMANENT` buffer is). An empty first read raises
/// `JERR_INPUT_EMPTY`; a later empty read warns `JWRN_JPEG_EOF` and
/// fabricates `FF D9`.
///
/// Reentrancy matches stock's shared-buffer shape: if a caller's
/// `emit_message` re-enters this fill, the nested call overwrites the same
/// buffer and the outer dry-read path then publishes the static fake EOI
/// over it — exactly what stock's one permanent buffer does.
///
/// Only raw place reads/writes touch the private state here: this callback
/// is ABI-visible, so an outer shim frame may hold `&mut
/// DecompressPrivate` while a caller-installed callback re-enters —
/// forming another `&mut` in this frame would alias it.
unsafe extern "C" fn stdio_fill_input_buffer(cinfo: *mut c_void) -> CBoolean {
    static FAKE_EOI: [u8; 2] = [0xFF, 0xD9];
    extern "C" {
        fn fread(ptr: *mut c_void, size: usize, n: usize, f: *mut c_void) -> usize;
    }
    let pp: *mut DecompressPrivate = decompress_private_raw(cinfo) as *mut DecompressPrivate;
    if pp.is_null() {
        return 0;
    }
    // SAFETY: raw place reads of Copy fields.
    let file: *mut c_void = unsafe { (*pp).stdio_file };
    let backing: *mut u8 = unsafe { (*pp).stdio_fill_backing };
    if file.is_null() || backing.is_null() {
        return 0;
    }
    // Move the remainder out bitwise (no reference to the raw-deref place);
    // whatever is not served this call is written back the same way.
    // SAFETY: `pp` is live; the field holds a valid Vec.
    let mut remainder: Vec<u8> =
        unsafe { std::ptr::replace(&raw mut (*pp).stdio_remainder, Vec::new()) };
    let served: usize = if remainder.is_empty() {
        // SAFETY: `backing` is the permanent STDIO_INPUT_BUF_SIZE
        // allocation; `file` is the caller's stream per the
        // `jpeg_stdio_src` contract.
        let got: usize = unsafe { fread(backing as *mut c_void, 1, STDIO_INPUT_BUF_SIZE, file) };
        if got == 0 {
            // SAFETY: raw place read.
            if unsafe { (*pp).stdio_start_of_file } {
                invoke_error_exit(cinfo, JERR_INPUT_EMPTY);
                return 0;
            }
            // Stock warns before fabricating the EOI (`jdatasrc.c:110`).
            // No private borrow exists here: the caller's `emit_message`
            // may re-enter the shim.
            // SAFETY: `cinfo` has `j_common_ptr` layout.
            unsafe { emit_message_no_parms(cinfo, JWRN_JPEG_EOF, -1) };
            // SAFETY: `src` is this manager.
            unsafe {
                let c: *mut JpegDecompressPublic = cinfo as *mut JpegDecompressPublic;
                if !(*c).src.is_null() {
                    (*(*c).src).next_input_byte = FAKE_EOI.as_ptr();
                    (*(*c).src).bytes_in_buffer = 2;
                }
            }
            return 1;
        }
        got
    } else {
        let n: usize = remainder.len().min(STDIO_INPUT_BUF_SIZE);
        // SAFETY: `n` bytes fit both the remainder and the backing buffer.
        unsafe { std::ptr::copy_nonoverlapping(remainder.as_ptr(), backing, n) };
        if remainder.len() > n {
            remainder.drain(..n);
            // SAFETY: raw place write; drops the placeholder Vec::new().
            unsafe { (*pp).stdio_remainder = remainder };
        }
        n
    };
    // SAFETY: raw place write.
    unsafe { (*pp).stdio_start_of_file = false };
    // SAFETY: as above; publish the window from the permanent buffer.
    unsafe {
        let c: *mut JpegDecompressPublic = cinfo as *mut JpegDecompressPublic;
        if !(*c).src.is_null() {
            (*(*c).src).next_input_byte = backing;
            (*(*c).src).bytes_in_buffer = served;
        }
    }
    1
}
/// The static fake-EOI upstream hands back at end of buffer
/// (`jdatasrc.c::fill_mem_input_buffer`). Only the first two bytes are used.
static FAKE_EOI: [u8; 4] = [0xFF, 0xD9, 0x00, 0x00];

/// `fill_input_buffer` for the built-in memory source.
///
/// Mirrors `jdatasrc.c::fill_mem_input_buffer`: the whole datastream is
/// expected to live in the supplied buffer, so a request for more is an error —
/// warn `JWRN_JPEG_EOF` and insert a fake `FF D9`.
///
/// This used to return TRUE while supplying no bytes. That reads as "more data
/// arrived" to every caller, and it made `jpeg_resync_to_restart`'s scan-forward
/// report suspension on a source that can never resume — stock returns TRUE
/// with an unread EOI instead (P4-97 review).
unsafe extern "C" fn default_fill_input_buffer(cinfo: *mut c_void) -> CBoolean {
    // SAFETY: `cinfo` has `j_common_ptr` layout; `emit_message_no_parms` holds
    // no reference across the callback it invokes.
    unsafe { emit_message_no_parms(cinfo, JWRN_JPEG_EOF, -1) };
    // SAFETY: caller passes the decompress object owning this manager.
    if let Some(c) = unsafe { cinfo_mut(cinfo) } {
        if !c.src.is_null() {
            // SAFETY: non-NULL and ABI-shaped; borrow ends with the statement.
            unsafe {
                (*c.src).next_input_byte = FAKE_EOI.as_ptr();
                (*c.src).bytes_in_buffer = 2;
            }
        }
    }
    1
}
unsafe extern "C" fn noop_skip_input_data(cinfo: *mut c_void, num_bytes: c_long) {
    if num_bytes <= 0 {
        return;
    }
    if let Some(c) = unsafe { cinfo_mut(cinfo) } {
        if !c.src.is_null() {
            let src: &mut JpegSourceMgr = unsafe { &mut *c.src };
            let skip: usize = num_bytes as usize;
            if skip >= src.bytes_in_buffer {
                src.next_input_byte = std::ptr::null();
                src.bytes_in_buffer = 0;
            } else {
                // SAFETY: we computed offset < bytes_in_buffer.
                src.next_input_byte = unsafe { src.next_input_byte.add(skip) };
                src.bytes_in_buffer -= skip;
            }
        }
    }
}
/// The source manager's default `resync_to_restart`.
///
/// P4-97 requires this and the exported [`jpeg_resync_to_restart`] to share
/// **one** C-exact implementation; both forward to `resync_to_restart_impl`, so
/// the callback installed here cannot drift from the symbol a C consumer calls
/// directly. (It used to return a constant `TRUE`, i.e. "resync always
/// succeeded", without inspecting `unread_marker` at all.)
unsafe extern "C" fn default_resync_to_restart(cinfo: *mut c_void, desired: c_int) -> CBoolean {
    // SAFETY: invoked by our own decode path with the `cinfo` that owns this
    // source manager, so it satisfies `resync_to_restart_impl`'s contract.
    unsafe { resync_to_restart_impl(cinfo, desired) }
}
unsafe extern "C" fn noop_term_source(_cinfo: *mut c_void) {}

/// Attach a source manager that reads from an already-in-memory byte
/// slice. Matches libjpeg `jpeg_mem_src(cinfo, buf, size)`.
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `buf` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
///
/// `inbuffer` is **retained**: this function stores it on `cinfo` and every
/// later read goes through it, so it must stay valid and unmoved until the
/// source is replaced or the `cinfo` is finished, aborted, or destroyed.
/// Valid-for-this-call is not enough — see
/// [Retained pointers](crate#pointer-contract).
#[no_mangle]
pub unsafe extern "C" fn jpeg_mem_src(
    cinfo: *mut c_void,
    buf: *const u8,
    size: std::os::raw::c_ulong,
) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };

        // Upstream treats an empty input as fatal before touching any state
        // (`jdatasrc.c`: `if (inbuffer == NULL || insize == 0) ERREXIT(cinfo,
        // JERR_INPUT_EMPTY)`). We used to accept it and install a source
        // manager over a NULL pointer, so the failure surfaced later as a
        // decode error — or not at all — instead of at the call C rejects
        // (P4-109).
        if buf.is_null() || size == 0 {
            invoke_error_exit(cinfo, JERR_INPUT_EMPTY);
            return;
        }
        // Upstream refuses to reuse a source manager it did not create
        // (`jdatasrc.c:270-279`); the stdio family is foreign to the mem
        // family too (oracle m3/m6: stock raises `JERR_BUFFER_SIZE`).
        // Identity is "the manager this shim installed for this family":
        // `c.src` must be our own box AND the recorded family must match —
        // upstream's `init_source` comparison without the fn-pointer-ICF
        // hazard. P4-109, #469.
        if !c.src.is_null() {
            // An address comparison only: no reference to the manager.
            let ours: bool = priv_state
                .source_mgr
                .as_ref()
                .is_some_and(|mgr: &PublishedBox<JpegSourceMgr>| std::ptr::eq(mgr.as_ptr(), c.src));
            if !ours || priv_state.source_mgr_kind != ShimSourceKind::Mem {
                invoke_error_exit(cinfo, JERR_BUFFER_SIZE);
                return;
            }
        }
        let len: usize = size as usize;
        priv_state.source = JpegSource::Memory { ptr: buf, len };
        priv_state.stdio_file = std::ptr::null_mut();
        priv_state.source_mgr_kind = ShimSourceKind::Mem;
        install_source_mgr(c, priv_state, buf, len);
        // Restore the mem family's callbacks in case the slot previously
        // held the stdio family's (unreachable today — the guard above
        // refuses cross-installs — but the invariant is cheap to keep
        // local).
        if let Some(mgr) = priv_state.source_mgr.as_ref() {
            let mgr: *mut JpegSourceMgr = mgr.as_ptr();
            // SAFETY: the live manager `install_source_mgr` just published;
            // written through the published pointer itself (P4-335).
            unsafe {
                (*mgr).init_source = Some(noop_init_source);
                (*mgr).fill_input_buffer = Some(default_fill_input_buffer);
            }
        }
    })
}

/// Attach a source manager that reads from a `FILE *`. libjpeg's signature
/// takes `FILE *`; we accept `*mut c_void` since stable Rust does not
/// commit to an `stdio::FILE` layout. Reads go through C `fread` on that
/// stream — no `fileno`, no fd duplication — so the platform's own stdio
/// buffering and fd offset apply, on every platform.
///
/// The bytes are pulled lazily by the chunked drain at `jpeg_read_header`
/// time (`stdio_drain_to_eoi`), which stops at the datastream's EOI: a
/// pre-positioned stream decodes from its current position, and bytes past
/// the chunk containing EOI stay readable by the caller — stock's
/// `jdatasrc.c` reader semantics (P4-109, #469).
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `infile` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
///
/// `infile` is **retained**: the `FILE *` is stored on `cinfo` and read during
/// later calls, so it must stay open until the source is replaced or the
/// `cinfo` is finished, aborted, or destroyed — see
/// [Retained pointers](crate#pointer-contract). A NULL `infile` is ignored
/// outright — stock has no such check, and disarming the already-installed
/// source instead would strand a stale `FILE *` for the next parse.
#[no_mangle]
pub unsafe extern "C" fn jpeg_stdio_src(cinfo: *mut c_void, infile: *mut c_void) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        if infile.is_null() {
            // Stock has no NULL check and would crash; a defensive no-op
            // keeps memory safety without inventing an error stock lacks.
            // Touch NOTHING: dropping `source` here would discard a
            // previously-installed mem source while an earlier
            // `stdio_file` stayed armed, so the next `jpeg_read_header`
            // would fread a stale — possibly closed — `FILE *`.
            return;
        }
        // Upstream's identity check, as in `jpeg_mem_src` above: a manager
        // the stdio family did not create is foreign (oracle m5: installing
        // stdio over mem raises `JERR_BUFFER_SIZE` on stock). P4-109, #469.
        if !c.src.is_null() {
            // An address comparison only: no reference to the manager.
            let ours: bool = priv_state
                .source_mgr
                .as_ref()
                .is_some_and(|mgr: &PublishedBox<JpegSourceMgr>| std::ptr::eq(mgr.as_ptr(), c.src));
            if !ours || priv_state.source_mgr_kind != ShimSourceKind::Stdio {
                invoke_error_exit(cinfo, JERR_BUFFER_SIZE);
                return;
            }
        }
        // Defer all reading to the chunked drain at `jpeg_read_header`
        // (`stdio_drain_to_eoi`): reads go through C `fread` on the
        // caller's stream, so the stdio buffer and fd offset behave as
        // stock's chunked reader once an image is finished (before that
        // the drain is ahead of it, P4-164 gap 4) — a pre-positioned stream
        // decodes from its current position, and trailing bytes beyond
        // the chunk containing EOI stay readable (oracle f1/f2). The
        // previous implementation slurped the whole file through a
        // dup'd fd, which skipped stdio-buffered bytes and consumed
        // trailers (P4-109, #469).
        priv_state.source = JpegSource::None;
        priv_state.stdio_file = infile;
        priv_state.stdio_start_of_file = true;
        priv_state.stdio_remainder.clear();
        // Allocate the permanent read buffer once per handle; a later
        // re-install reuses it, so the published window address never
        // changes for the handle's life (stock's JPOOL_PERMANENT buffer).
        if priv_state.stdio_fill_backing.is_null() {
            priv_state.stdio_fill_backing =
                Box::into_raw(Box::new([0u8; STDIO_INPUT_BUF_SIZE])) as *mut u8;
        }
        priv_state.source_mgr_kind = ShimSourceKind::Stdio;
        install_source_mgr(c, priv_state, std::ptr::null(), 0);
        // Swap in the stdio family's callbacks (identity + fread fill).
        if let Some(mgr) = priv_state.source_mgr.as_ref() {
            let mgr: *mut JpegSourceMgr = mgr.as_ptr();
            // SAFETY: as in `jpeg_mem_src`.
            unsafe {
                (*mgr).init_source = Some(stdio_init_source);
                (*mgr).fill_input_buffer = Some(stdio_fill_input_buffer);
            }
        }
    })
}

/// Why `stdio_drain_to_eoi` gave up: an empty stream (stock's
/// `JERR_INPUT_EMPTY` shape) or the 256 MiB no-EOI accumulation cap
/// (raised as `JERR_OUT_OF_MEMORY`, the bridge drain's cap case).
enum StdioDrainError {
    Empty,
    CapExceeded,
}

/// Chunked stdio drain (P4-109, #469): `fread` the caller's stream in
/// 4096-byte chunks — through its stdio buffer, from its current position —
/// until the marker walk (`scan_next_boundary`, which skips APPn/COM segment
/// bodies so an embedded EXIF-thumbnail EOI cannot end the walk early, and
/// reads no byte twice, P4-386) reaches the datastream's EOI, that of a
/// tables-only stream too. The walk starts from the unconsumed published
/// window, as stock's parse does ([`take_unconsumed_stdio_input`]). Bytes read
/// past the EOI within the final chunk are retained in `stdio_remainder` until
/// the datastream's source drops, when [`retire_window_over_owned_source`]
/// serves them as the window — what stock keeps in `bytes_in_buffer`. Returns
/// the image bytes, or what was read if the stream has no SOI or ends without
/// EOI (the lenient truncated-stream path);
/// a stream that yielded nothing at all and the cap below are the two `Err`
/// arms.
///
/// Accumulation is capped at the same 256 MiB as the caller-source bridge
/// drain: a stream that produces that much without an EOI (e.g. junk with
/// no SOS for the walk to anchor on) will never be satisfied, and the cap
/// turns an unbounded read into a clean error.
fn stdio_drain_to_eoi(priv_state: &mut DecompressPrivate) -> Result<Vec<u8>, StdioDrainError> {
    const CHUNK: usize = STDIO_INPUT_BUF_SIZE;
    const MAX_BYTES: usize = 256 * 1024 * 1024;
    extern "C" {
        fn fread(ptr: *mut c_void, size: usize, n: usize, f: *mut c_void) -> usize;
    }
    let file: *mut c_void = priv_state.stdio_file;
    if file.is_null() {
        return Err(StdioDrainError::Empty);
    }
    // Stock parses from the published window, then from the stream
    // (`jdatasrc.c`: `init_source` keeps the buffer "for reading a series
    // of images from one source"). The unconsumed window comes first: it
    // holds what a previous finish left (P4-164 gap 1) or what a caller's
    // ABI-level fill served before this header (gap 2). The remainder is
    // whatever the drain read past an EOI that no window holds yet.
    let mut acc: Vec<u8> = take_unconsumed_stdio_input(priv_state);
    let mut cursor: usize = 2; // just past the SOI
    loop {
        if is_no_jpeg(&acc) {
            return Ok(acc);
        }
        // Walk as far as the buffered bytes allow.
        match scan_next_boundary(&acc, cursor) {
            MarkerBoundary::Sos(off) => {
                cursor = off;
                continue;
            }
            MarkerBoundary::Eoi(off) => {
                // Keep the post-EOI overshoot for the next image.
                priv_state.stdio_remainder = acc.split_off(off);
                priv_state.stdio_start_of_file = false;
                return Ok(acc);
            }
            MarkerBoundary::NeedMore(resume) => cursor = resume,
        }
        // Need more bytes: one fread chunk.
        let old_len: usize = acc.len();
        acc.resize(old_len + CHUNK, 0);
        // SAFETY: the freshly-resized tail is a live CHUNK-byte region;
        // `file` is the caller's stream per the `jpeg_stdio_src` contract.
        let got: usize =
            unsafe { fread(acc.as_mut_ptr().add(old_len) as *mut c_void, 1, CHUNK, file) };
        acc.truncate(old_len + got);
        if got == 0 {
            // EOF without EOI: hand back what exists (truncated stream);
            // downstream reports the decode error, as the lenient bridge
            // drain does.
            priv_state.stdio_start_of_file = acc.is_empty() && priv_state.stdio_start_of_file;
            if acc.is_empty() {
                return Err(StdioDrainError::Empty);
            }
            return Ok(acc);
        }
        priv_state.stdio_start_of_file = false;
        if acc.len() > MAX_BYTES {
            // Free the accumulation before the caller raises: its
            // `error_exit` ends in longjmp, which runs no Rust destructor
            // on that frame (same reasoning as the bridge drain's cap).
            drop(acc);
            return Err(StdioDrainError::CapExceeded);
        }
    }
}

/// Create a `JpegSourceMgr` if needed, and point `cinfo.src` at it with
/// `next_input_byte` / `bytes_in_buffer` already pre-loaded.
fn install_source_mgr(
    c: &mut JpegDecompressPublic,
    priv_state: &mut DecompressPrivate,
    ptr: *const u8,
    len: usize,
) {
    let mgr: *mut JpegSourceMgr = match priv_state.source_mgr.as_ref() {
        Some(existing) => {
            let mgr: *mut JpegSourceMgr = existing.as_ptr();
            // SAFETY: the live manager this object published; rewritten in
            // place through that same pointer, as upstream's second
            // `jpeg_mem_src` rewrites its permanent manager, so a copy of
            // `cinfo->src` a caller holds stays usable (P4-335).
            unsafe {
                (*mgr).next_input_byte = ptr;
                (*mgr).bytes_in_buffer = len;
            }
            mgr
        }
        None => priv_state
            .source_mgr
            .insert(PublishedBox::new(JpegSourceMgr {
                next_input_byte: ptr,
                bytes_in_buffer: len,
                init_source: Some(noop_init_source),
                fill_input_buffer: Some(default_fill_input_buffer),
                skip_input_data: Some(noop_skip_input_data),
                resync_to_restart: Some(default_resync_to_restart),
                term_source: Some(noop_term_source),
            }))
            .as_ptr(),
    };
    c.src = mgr;
}

/// Whether the shim manager's published window lies over the `Owned`
/// source buffer — where the stdio drain publishes it in `jpeg_read_header`,
/// and so the window that dangles once that buffer is freed. A zero-capacity
/// buffer owns no allocation and cannot dangle.
fn window_over_owned_source(priv_state: &DecompressPrivate) -> bool {
    let (start, len): (usize, usize) = match &priv_state.source {
        JpegSource::Owned(v) if v.capacity() != 0 => (v.as_ptr() as usize, v.len()),
        _ => return false,
    };
    match priv_state.source_mgr.as_ref() {
        Some(mgr) => {
            let mgr: *const JpegSourceMgr = mgr.as_ptr();
            // SAFETY: the live published manager, read through its own
            // pointer; no callback is running.
            let (at, available): (*const u8, usize) =
                unsafe { ((*mgr).next_input_byte, (*mgr).bytes_in_buffer) };
            window_within(start, len, at as usize, available)
        }
        None => false,
    }
}

/// Whether a window of `available` bytes at address `at` lies inside the
/// `len` bytes at `start`, its one-past-the-end included when the window is
/// empty (a fully consumed window). Every byte must be inside, not just the
/// first: one past the end of one allocation can be the first byte of the
/// next, so a non-empty window starting there — the stdio buffer, should it
/// follow the drained one — belongs to that next allocation.
fn window_within(start: usize, len: usize, at: usize, available: usize) -> bool {
    at.checked_sub(start)
        .and_then(|offset| offset.checked_add(available))
        .is_some_and(|end| end <= len)
}

/// Publish the shim manager's window over the whole `Owned` source buffer:
/// the stdio drain's datastream, which the decode reads in place.
fn publish_window_over_owned_source(priv_state: &mut DecompressPrivate) {
    if let (Some(mgr), JpegSource::Owned(v)) = (priv_state.source_mgr.as_ref(), &priv_state.source)
    {
        let mgr: *mut JpegSourceMgr = mgr.as_ptr();
        // SAFETY: the live published manager, written through its own pointer.
        unsafe {
            (*mgr).next_input_byte = v.as_ptr();
            (*mgr).bytes_in_buffer = v.len();
        }
    }
}

/// Call before `priv_state.source` is dropped or replaced (P4-164 gap 1,
/// #742). If the shim manager's window lies over the `Owned` buffer about to
/// be freed, move it to the post-EOI leftover: up to one chunk of
/// `stdio_remainder`, served into the permanent `stdio_fill_backing` exactly
/// as `stdio_fill_input_buffer` serves it. The drain stopped at the chunk
/// holding the EOI, so that is the tail stock's one permanent buffer still
/// holds after finish (`jdatasrc.c` never discards it between images); with
/// no remainder the window is empty. The next drain starts from it
/// ([`unconsumed_stdio_window`]), so the bytes are neither lost nor read
/// twice.
///
/// A window anywhere else is left alone: it is not about to dangle, and it
/// may hold bytes the caller has yet to consume — an abort after a finish
/// must not clobber the window that finish published.
fn retire_window_over_owned_source(priv_state: &mut DecompressPrivate) {
    if !window_over_owned_source(priv_state) {
        return;
    }
    let backing: *mut u8 = priv_state.stdio_fill_backing;
    let (ptr, served): (*const u8, usize) = if backing.is_null() {
        // Only the stdio drain publishes over an `Owned` buffer, and
        // `jpeg_stdio_src` allocates the backing before any drain; an
        // empty window is the safe answer should that ever change.
        (std::ptr::null(), 0)
    } else {
        let n: usize = priv_state.stdio_remainder.len().min(STDIO_INPUT_BUF_SIZE);
        // SAFETY: `backing` is the live STDIO_INPUT_BUF_SIZE allocation, a
        // distinct allocation from the remainder, and `n` bytes fit both.
        unsafe { std::ptr::copy_nonoverlapping(priv_state.stdio_remainder.as_ptr(), backing, n) };
        // Bytes past one chunk stay behind the window, the order the next
        // drain and the next fill both take them in.
        priv_state.stdio_remainder.drain(..n);
        (backing as *const u8, n)
    };
    if let Some(mgr) = priv_state.source_mgr.as_ref() {
        let mgr: *mut JpegSourceMgr = mgr.as_ptr();
        // SAFETY: the live published manager, written through its own pointer.
        unsafe {
            (*mgr).next_input_byte = ptr;
            (*mgr).bytes_in_buffer = served;
        }
    }
}

/// Everything the stdio source has read and the library has not yet parsed,
/// in stream order: the unconsumed window ([`unconsumed_stdio_window`]),
/// then `stdio_remainder`. Both are emptied, the window by marking its bytes
/// consumed: a drain republishes the window over its result when it
/// succeeds, but one that fails after this (the 256 MiB cap) must not leave
/// the bytes advertised, or a header retried after the error would parse
/// them twice.
fn take_unconsumed_stdio_input(priv_state: &mut DecompressPrivate) -> Vec<u8> {
    let window: &[u8] = unconsumed_stdio_window(priv_state);
    let taken: usize = window.len();
    let mut acc: Vec<u8> = Vec::with_capacity(taken + priv_state.stdio_remainder.len());
    acc.extend_from_slice(window);
    acc.append(&mut priv_state.stdio_remainder);
    if taken != 0 {
        if let Some(mgr) = priv_state.source_mgr.as_ref() {
            let mgr: *mut JpegSourceMgr = mgr.as_ptr();
            // SAFETY: the live published manager, read and written through
            // its own pointer.
            unsafe {
                (*mgr).next_input_byte = (*mgr).next_input_byte.wrapping_add(taken);
                (*mgr).bytes_in_buffer = 0;
            }
        }
    }
    acc
}

/// The shim manager's unconsumed window, when it lies inside the permanent
/// `stdio_fill_backing` buffer: what a source drop left there
/// ([`retire_window_over_owned_source`]) or what a caller's ABI-level fill
/// served. Stock's parse starts from the window, so the stdio drain must
/// too (P4-164 gaps 1 and 2). A window anywhere else — NULL, the static fake
/// EOI, the drained `Owned` buffer the drain itself already took, memory a
/// caller pointed it at — or one whose length runs past the buffer yields
/// nothing.
fn unconsumed_stdio_window(priv_state: &DecompressPrivate) -> &[u8] {
    let backing: *mut u8 = priv_state.stdio_fill_backing;
    let Some(mgr) = priv_state.source_mgr.as_ref() else {
        return &[];
    };
    let mgr: *const JpegSourceMgr = mgr.as_ptr();
    // SAFETY: the live published manager, read through its own pointer.
    let (len, at): (usize, usize) =
        unsafe { ((*mgr).bytes_in_buffer, (*mgr).next_input_byte as usize) };
    let base: usize = backing as usize;
    if backing.is_null()
        || len == 0
        || at < base
        || at - base > STDIO_INPUT_BUF_SIZE
        || len > STDIO_INPUT_BUF_SIZE - (at - base)
    {
        return &[];
    }
    // SAFETY: `[at, at + len)` lies inside the live STDIO_INPUT_BUF_SIZE
    // allocation (checked above). The slice is derived from `backing` itself,
    // so it carries that allocation's provenance rather than whatever the
    // caller stored in `next_input_byte`.
    unsafe { std::slice::from_raw_parts(backing.add(at - base), len) }
}

/// Whether `bytes`, the start of a datastream, are enough to see that it has no
/// SOI. Upstream reads no more of such a stream either (`first_marker`).
fn is_no_jpeg(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && !bytes.starts_with(&[0xFF, 0xD8])
}

/// Whether the header of a datastream goes on behind `bytes`, its start, though
/// they end with an EOI. That EOI is then the one of an Exif thumbnail, in an APPn
/// or COM segment or at its end, not that of the file (P4-385). `walked` is where
/// the walk stopped the last time.
///
/// In another segment the EOI ends the file. The length of that segment is
/// damaged, and a source that waits for the rest of it would wait forever.
fn header_goes_on(bytes: &[u8], walked: &mut usize) -> bool {
    let MarkerBoundary::NeedMore(marker_at) = scan_next_boundary(bytes, *walked) else {
        return false;
    };
    *walked = marker_at;
    match bytes.get(marker_at + 1..) {
        // No more bytes complete a segment whose length is below 2.
        Some(&[0xE0..=0xEF | 0xFE, high, low, ..]) => u16::from_be_bytes([high, low]) >= 2,
        Some(&[_, ..]) => false,
        // Nothing behind the last segment.
        _ => true,
    }
}

/// Drain a caller-installed source manager (`cinfo.src`) into a
/// contiguous owned buffer.
///
/// Pillow's `_imaging.so` (and similarly libtiff's libjpeg consumer)
/// installs its own `jpeg_source_mgr` directly without going through
/// our `jpeg_mem_src`/`jpeg_stdio_src`. Without bridging that
/// installation, our decoder sees `JpegSource::None` and can't make
/// progress.
///
/// Protocol per `references/libjpeg-turbo/src/jdatasrc.c`:
///   1. `init_source(cinfo)` if non-NULL — gives the caller a chance
///      to pre-load `next_input_byte` / `bytes_in_buffer`.
///   2. Drain the current public buffer (PIL's `jpeg_buffer_src` already
///      pre-loads it before our `jpeg_read_header` runs, so this step
///      typically captures the whole image).
///   3. If we haven't seen `FF D9` (EOI), call `fill_input_buffer` and
///      drain again — repeat until EOI or `fill_input_buffer` returns
///      FALSE (suspension) or the safety cap (256 MiB) is reached.
///
/// Returns `Ok(None)` when no source manager is present or when
/// `fill_input_buffer` suspends before EOI (the partial accumulation is
/// parked in `bridge_partial` for the retry). Callers fall through to their
/// suspension handling, which ends at the `JpegSource::None` "no JPEG source
/// attached" path when nothing was parked. Returns `Err` when the safety cap
/// is hit: the failure is recorded in `last_error`, and the `extern "C"`
/// caller raises it once this frame has returned (P4-302).
///
/// # Safety
/// `c` must be a live `JpegDecompressPublic` that the caller continues
/// to own across this call. `c.src` (if non-NULL) must point to a
/// `jpeg_source_mgr` that follows the libjpeg ABI, including ABI-
/// compatible callback pointers.
unsafe fn drain_caller_source_mgr(
    c: &mut JpegDecompressPublic,
    priv_state: &mut DecompressPrivate,
) -> Result<Option<Vec<u8>>, ClassicRaise> {
    let src_ptr: *mut JpegSourceMgr = c.src;
    if src_ptr.is_null() {
        return Ok(None);
    }
    let cinfo_ptr: *mut c_void = c as *mut JpegDecompressPublic as *mut c_void;

    // No long-lived `&mut JpegSourceMgr` is taken here. `init_source` and
    // `fill_input_buffer` both receive `cinfo` and are expected to mutate the
    // manager through it, so holding an exclusive Rust reference across either
    // would alias it — UB, and reachable now that the built-in
    // `default_fill_input_buffer` writes the fake-EOI buffer back (P4-97
    // review). Every access below is scoped to a single statement.

    // Step 1: init_source. Only invoke once per bridge cycle —
    // otherwise a non-blocking caller's init_source might reset its
    // internal stream cursor on every retry. We detect "first call"
    // by `bridge_partial.is_empty()` (no prior partial drain in flight).
    let is_first_call: bool = priv_state.bridge_partial.is_empty();
    if is_first_call {
        // Just past the SOI.
        priv_state.body_scan_cursor = 2;
        // SAFETY: `src_ptr` is non-NULL and ABI-shaped; the read of the fn
        // pointer ends before the call, so nothing is borrowed across it.
        let init = unsafe { (*src_ptr).init_source };
        if let Some(init) = init {
            // SAFETY: caller-provided callback honoring the libjpeg
            // `void (*init_source)(j_decompress_ptr)` prototype.
            unsafe {
                init(cinfo_ptr);
            }
        }
    }

    // Resume from a prior suspended drain if there was one.
    let mut accumulator: Vec<u8> = std::mem::take(&mut priv_state.bridge_partial);
    // Cap accumulation at 256 MiB. A misbehaving callback that keeps
    // returning TRUE without setting `bytes_in_buffer = 0` would
    // otherwise loop forever; the cap forces a clean abort instead.
    const MAX_BYTES: usize = 256 * 1024 * 1024;

    loop {
        // Step 2a: drain whatever is currently in the public buffer.
        // SAFETY: `src_ptr` is non-NULL and ABI-shaped; each access is scoped.
        let (next, avail): (*const u8, usize) =
            unsafe { ((*src_ptr).next_input_byte, (*src_ptr).bytes_in_buffer) };
        if avail > 0 && !next.is_null() {
            // SAFETY: caller's ABI promises `next_input_byte` is valid
            // for `bytes_in_buffer` reads.
            let chunk: &[u8] = unsafe { std::slice::from_raw_parts(next, avail) };
            accumulator.extend_from_slice(chunk);
            // SAFETY: advancing within the asserted-valid window; the borrow
            // ends with this statement.
            unsafe {
                (*src_ptr).next_input_byte = next.add(avail);
                (*src_ptr).bytes_in_buffer = 0;
            }
        }

        // Step 2b: stop if we've seen the End-Of-Image marker (FF D9).
        // libjpeg's contract guarantees a JPEG stream always ends with
        // EOI; once we've captured it, the decoder doesn't need more
        // bytes regardless of what the source manager has buffered.
        if accumulator.ends_with(&[0xFF, 0xD9])
            && !header_goes_on(&accumulator, &mut priv_state.body_scan_cursor)
            || is_no_jpeg(&accumulator)
        {
            return Ok(Some(accumulator));
        }

        if accumulator.len() > MAX_BYTES {
            // Freed here, before the message is allocated and before the
            // caller raises. A conforming caller's `error_exit` ends in
            // `longjmp`, which unwinds the C way and runs no Rust destructor,
            // and `accumulator` was moved out of `bridge_partial`, so nothing
            // else can reach it either. Raised with it live, every rejected
            // stream would strand a quarter gigabyte that not even
            // `jpeg_destroy_decompress` could recover.
            //
            // `Ok(None)` means *suspension* to every caller of this helper,
            // and a source that has already produced 256 MiB without an EOI
            // will never be satisfied by another refill — so the honest answer
            // is an error, not "try again". Without it the header drain
            // reports the same thing a momentarily-dry socket does, and a
            // conforming caller retries forever, re-accumulating a fresh
            // 256 MiB each time. The failure is returned, not raised: `c` and
            // `priv_state` are arguments, protected for this whole call, and
            // the handler may free the private state (P4-302).
            drop(accumulator);
            return Err(record_classic_error(
                &mut priv_state.last_error,
                "jpeg_read_header: source produced more than the 256 MiB \
                 buffering cap without an EOI marker",
                JERR_OUT_OF_MEMORY,
                Some(OOM_CASE_SUSPENDED_BODY_CAP),
            ));
        }

        // Step 3: fetch more bytes from the caller.
        // SAFETY: as above; the fn pointer is copied out before the call so
        // nothing is borrowed across it.
        let fill: unsafe extern "C" fn(*mut c_void) -> CBoolean =
            match unsafe { (*src_ptr).fill_input_buffer } {
                Some(f) => f,
                // No callback and no EOI yet → end of stream from a
                // pre-loaded buffer (typical static-source case).
                None => return Ok(Some(accumulator)),
            };
        // SAFETY: caller-supplied callback. A FALSE return means
        // "suspended; come back later". Park the partial accumulator
        // in `priv_state.bridge_partial` so the next retry resumes
        // from the same prefix instead of dropping the bytes whose
        // `next_input_byte` advance the caller's source manager has
        // already counted as consumed.
        let ok: CBoolean = unsafe { fill(cinfo_ptr) };
        if ok == 0 {
            priv_state.bridge_partial = accumulator;
            return Ok(None);
        }
        // SAFETY: re-read after the callback, which is expected to have
        // rewritten these fields.
        if unsafe { (*src_ptr).bytes_in_buffer } == 0 {
            // Successful fill but no bytes — treat as end of stream.
            return Ok(Some(accumulator));
        }
    }
}

/// Outcome of a single incremental pull from the caller's live source manager.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum PullResult {
    /// New bytes were appended to the accumulator.
    Progressed,
    /// `fill_input_buffer` returned `FALSE` — the source is dry right now
    /// (`JPEG_SUSPENDED`); the caller should retry after delivering more.
    Suspended,
    /// No callback, or a successful fill produced zero bytes — end of stream.
    Ended,
}

/// Pull one chunk from the caller's live source manager into `accumulator`:
/// drain whatever is currently in the public buffer, or — if it is empty —
/// call `fill_input_buffer` once. Drives a suspending source in lock-step for
/// `jpeg_consume_input` (P4-13), mirroring how `drain_caller_source_mgr`
/// consumes the public buffer but a single step at a time so suspension can be
/// surfaced between scan boundaries.
unsafe fn pull_more_from_source_mgr(
    c: &mut JpegDecompressPublic,
    accumulator: &mut Vec<u8>,
) -> PullResult {
    let src_ptr: *mut JpegSourceMgr = c.src;
    if src_ptr.is_null() {
        return PullResult::Ended;
    }
    let cinfo_ptr: *mut c_void = c as *mut JpegDecompressPublic as *mut c_void;

    // As in `drain_caller_source_mgr`: no exclusive Rust reference to the
    // manager may span `fill_input_buffer`, which is expected to rewrite it
    // through `cinfo` (P4-97 review). Accesses are scoped to one statement.

    // Drain whatever is already buffered first.
    // SAFETY: `src_ptr` is non-NULL and ABI-shaped.
    let (next, avail): (*const u8, usize) =
        unsafe { ((*src_ptr).next_input_byte, (*src_ptr).bytes_in_buffer) };
    if avail > 0 && !next.is_null() {
        // SAFETY: the ABI promises `next_input_byte` is valid for
        // `bytes_in_buffer` reads.
        let chunk: &[u8] = unsafe { std::slice::from_raw_parts(next, avail) };
        accumulator.extend_from_slice(chunk);
        // SAFETY: advancing within that window; borrow ends here.
        unsafe {
            (*src_ptr).next_input_byte = next.add(avail);
            (*src_ptr).bytes_in_buffer = 0;
        }
        return PullResult::Progressed;
    }

    // Buffer empty: ask the caller for more.
    // SAFETY: the fn pointer is copied out before the call.
    let fill: unsafe extern "C" fn(*mut c_void) -> CBoolean =
        match unsafe { (*src_ptr).fill_input_buffer } {
            Some(f) => f,
            None => return PullResult::Ended,
        };
    let ok: CBoolean = unsafe { fill(cinfo_ptr) };
    if ok == 0 {
        return PullResult::Suspended;
    }
    // SAFETY: re-read after the callback, which is expected to have rewritten
    // these fields.
    let (next, avail): (*const u8, usize) =
        unsafe { ((*src_ptr).next_input_byte, (*src_ptr).bytes_in_buffer) };
    if avail == 0 || next.is_null() {
        return PullResult::Ended;
    }
    // SAFETY: as above.
    let chunk: &[u8] = unsafe { std::slice::from_raw_parts(next, avail) };
    accumulator.extend_from_slice(chunk);
    // SAFETY: advancing within that window; borrow ends here.
    unsafe {
        (*src_ptr).next_input_byte = next.add(avail);
        (*src_ptr).bytes_in_buffer = 0;
    }
    PullResult::Progressed
}

/// Finish draining a `body_incomplete` (P4-13) stream to EOI, resuming the live
/// source manager and counting each later SOS into `input_scan_number`. Returns
/// `Ok(true)` once the body is complete (`eoi_seen` set, `body_incomplete`
/// cleared), or `Ok(false)` if the source suspended (caller should report
/// suspension and be retried). Returns `Err` when the 256 MiB cap trips: the
/// failure is recorded in `last_error`, and the `extern "C"` caller raises it
/// once this frame has returned (P4-302). Shared by `jpeg_start_decompress`
/// (non-buffered), `jpeg_read_coefficients`, `jpeg_read_raw_data` and
/// `jpeg12_read_raw_data`, which all need the complete buffer before parsing.
fn finish_body_drain(
    c: &mut JpegDecompressPublic,
    priv_state: &mut DecompressPrivate,
) -> Result<bool, ClassicRaise> {
    if !priv_state.body_incomplete {
        return Ok(true);
    }
    loop {
        let cursor: usize = priv_state.body_scan_cursor;
        match priv_state
            .source
            .as_bytes()
            .map(|b| scan_next_boundary(b, cursor))
        {
            Some(MarkerBoundary::Eoi(off)) => {
                priv_state.body_scan_cursor = off;
                priv_state.eoi_seen = true;
                priv_state.body_incomplete = false;
                rebuild_marker_list_from_source(c, priv_state);
                return Ok(true);
            }
            Some(MarkerBoundary::Sos(off)) => {
                priv_state.body_scan_cursor = off;
                c.input_scan_number = c.input_scan_number.saturating_add(1);
                continue;
            }
            // NeedMore: resume the next scan from where this one stalled (avoids
            // O(n²) rescans on a small-packet source). `None` (no source bytes)
            // leaves the cursor unchanged.
            Some(MarkerBoundary::NeedMore(resume)) => priv_state.body_scan_cursor = resume,
            None => {}
        }
        let pull: PullResult = match priv_state.source.as_owned_mut() {
            // SAFETY: `c` and `priv_state` are disjoint allocations.
            Some(buf) => unsafe { pull_more_from_source_mgr(c, buf) },
            None => return Ok(false),
        };
        match pull {
            PullResult::Progressed => {
                if priv_state.source.as_bytes().map_or(0, <[u8]>::len) > P4_13_MAX_BODY_BYTES {
                    // Cap tripped: clear `body_incomplete` so a retry can't
                    // re-enter the drain and append past the cap (bounds memory).
                    priv_state.body_incomplete = false;
                    // This is terminal, so say so. `Ok(false)` would spell
                    // *suspension* to a classic caller — "refill and
                    // retry" — and no refill can ever satisfy a stream that
                    // has already exceeded the cap. Worse, the drain has
                    // stopped short of EOI while looking, to every later
                    // query, exactly like one that finished. A resource limit
                    // is an error; report it as one. Returned rather than
                    // raised: `c` and `priv_state` are arguments, protected
                    // for this whole call, and the handler may free the
                    // private state (P4-302).
                    return Err(record_classic_error(
                        &mut priv_state.last_error,
                        "jpeg decode: suspended body exceeds the 256 MiB buffering cap",
                        JERR_OUT_OF_MEMORY,
                        Some(OOM_CASE_SUSPENDED_BODY_CAP),
                    ));
                }
            }
            PullResult::Suspended => return Ok(false),
            PullResult::Ended => {
                priv_state.eoi_seen = true;
                priv_state.body_incomplete = false;
                rebuild_marker_list_from_source(c, priv_state);
                return Ok(true);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// `jpeg_read_header` — subtask #5.
// ---------------------------------------------------------------------------

/// Map our internal `ColorSpace` to libjpeg's `J_COLOR_SPACE` int code.
fn colorspace_to_jcs(cs: libjpeg_turbo_rs::ColorSpace) -> c_int {
    use libjpeg_turbo_rs::ColorSpace;
    match cs {
        ColorSpace::Grayscale => JCS_GRAYSCALE,
        ColorSpace::Rgb => JCS_RGB,
        ColorSpace::YCbCr => JCS_YCBCR,
        ColorSpace::Cmyk => JCS_CMYK,
        ColorSpace::Ycck => JCS_YCCK,
        ColorSpace::Unknown => JCS_UNKNOWN,
    }
}

/// If `bytes` is a tables-only abbreviated JPEG datastream per
/// libjpeg.txt §6 (SOI, then zero or more DQT/DHT/DAC/COM/APPn/DRI
/// markers, then EOI, with no SOF or SOS), return `Some(prefix)` where
/// `prefix` is the byte run from the SOI through the last marker
/// before EOI — i.e. the input with the trailing `FF D9` (EOI)
/// stripped. The caller can splice this prefix in front of a strip
/// stream that starts with `FF D8` (after dropping its own SOI) to
/// form a single self-contained JPEG that `Decoder::new` parses
/// normally.
///
/// Returns `None` if the input isn't a clean tables-only datastream
/// (e.g. it has an SOF marker, or it's truncated, or it has a malformed
/// marker length). The caller falls back to the existing decode path.
///
/// JPEG marker bytes recognised here:
///   * `FF D8` — SOI (start)
///   * `FF D9` — EOI (end)
///   * `FF DA` — SOS (rejects: not tables-only)
///   * `FF C0..FF CF` minus `{C4, C8, CC}` — SOF variants (rejects)
///   * `FF C4` (DHT), `FF CC` (DAC), `FF DB` (DQT), `FF DD` (DRI),
///     `FF FE` (COM), `FF E0..FF EF` (APPn) — all valid in tables-only
///   * `FF D0..FF D7` (RST0..RST7), `FF 01` (TEM) — no length payload,
///     valid in tables-only (though unusual)
fn detect_tables_only(bytes: &[u8]) -> Option<Vec<u8>> {
    if bytes.len() < 4 {
        return None;
    }
    if bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }

    let mut i: usize = 2;
    let mut saw_eoi: bool = false;
    while i + 1 < bytes.len() {
        // Skip any FF padding the encoder may have inserted between
        // markers (some libjpeg-turbo encoders write FF FF as filler).
        while i < bytes.len() && bytes[i] == 0xFF && bytes.get(i + 1) == Some(&0xFF) {
            i += 1;
        }
        if i + 1 >= bytes.len() || bytes[i] != 0xFF {
            return None;
        }
        let marker: u8 = bytes[i + 1];
        i += 2;

        match marker {
            0xD9 => {
                saw_eoi = true;
                break;
            }
            0xD8 => return None, // unexpected duplicate SOI
            0xDA => return None, // SOS: not tables-only
            // SOF range: C0..CF minus C4 (DHT), C8 (reserved JPG), CC (DAC).
            0xC0..=0xCF if marker != 0xC4 && marker != 0xC8 && marker != 0xCC => {
                return None;
            }
            // No-payload markers (RST0..RST7, TEM).
            0xD0..=0xD7 | 0x01 => {}
            // Marker with 2-byte big-endian length (covers DQT/DHT/DAC,
            // DRI, COM, APPn, and any other length-bearing marker).
            _ => {
                if i + 2 > bytes.len() {
                    return None;
                }
                let len: usize = ((bytes[i] as usize) << 8) | (bytes[i + 1] as usize);
                if len < 2 || i + len > bytes.len() {
                    return None;
                }
                i += len;
            }
        }
    }

    if !saw_eoi {
        return None;
    }
    // i now points just past the EOI bytes (FF D9). Strip them so the
    // returned prefix can be spliced in front of a strip stream's body
    // (after the strip's leading FF D8) to form a complete JPEG.
    Some(bytes[..i - 2].to_vec())
}

/// Set every decompression option to its default, for the `jpeg_color_space`
/// that the header has just given: `default_decompress_parms` (`jdapimin.c`).
///
/// Upstream runs it when the first SOS of a datastream has been read, and
/// nowhere else. Finish and abort leave the options as they are, and so does a
/// datastream that ends without a scan (tables only). So an option belongs to
/// one image, and an application that reuses the object may size the rows of
/// the next one for the defaults. An option that outlived its image made those
/// rows too short (P4-299).
fn set_default_decompress_parms(c: &mut JpegDecompressPublic) {
    c.out_color_space = match c.jpeg_color_space {
        JCS_YCBCR => JCS_RGB,
        JCS_YCCK => JCS_CMYK,
        other => other,
    };
    c.scale_num = 1;
    c.scale_denom = 1;
    c.output_gamma = 1.0;
    c.buffered_image = 0;
    c.raw_data_out = 0;
    c.dct_method = 0; // JDCT_ISLOW
    c.do_fancy_upsampling = 1;
    c.do_block_smoothing = 1;
    c.quantize_colors = 0;
    c.dither_mode = 2; // JDITHER_FS
    c.two_pass_quantize = 1;
    c.desired_number_of_colors = 256;
    c.colormap = std::ptr::null_mut();
    c.enable_1pass_quant = 0;
    c.enable_external_quant = 0;
    c.enable_2pass_quant = 0;
}

/// What `jpeg_read_header` raises for a datastream without a readable header,
/// with the two parameters of the message (P4-379).
///
/// `JPEG_SUSPENDED` would ask for data that cannot come. All of the datastream
/// is there: `jpeg_mem_src` hands it over at once, and a file has been read to
/// its end. Upstream puts an EOI behind such data (`jdatasrc.c`) and fails too,
/// unless the first SOS is there.
/// Of a suspended source only the first two bytes count.
fn unreadable_header(bytes: &[u8]) -> (c_int, [c_int; 2]) {
    match *bytes {
        [] => (JERR_INPUT_EMPTY, [0; 2]),
        [first] => (JERR_NO_SOI, [first.into(), 0xFF]),
        [first, second, ..] if [first, second] != [0xFF, 0xD8] => {
            (JERR_NO_SOI, [first.into(), second.into()])
        }
        // Upstream has several codes for the other causes.
        _ => (JERR_BAD_LENGTH, [0; 2]),
    }
}

/// Peek at the JPEG header to populate `cinfo.image_width` etc. without
/// triggering a full decode. Uses the Rust-side `Decoder::new` which
/// only parses markers up to (but not including) entropy-coded data.
///
/// `require_image` mirrors libjpeg's `jpeg_read_header(cinfo, require_image)`
/// flag (libjpeg.txt §6, jdapimin.c::jpeg_read_header). When the input is
/// a tables-only abbreviated datastream:
///   * `require_image == TRUE`  — invoke `error_exit` with `JERR_NO_IMAGE`
///     so a `setjmp`/`longjmp` consumer recovers cleanly. The classic
///     contract for callers that don't care about tables: "I asked for
///     a real image header; you didn't give me one; fail loudly."
///   * `require_image == FALSE` — return `JPEG_HEADER_TABLES_ONLY` so
///     the caller can read the tables and use them on a subsequent
///     image-only datastream (the libtiff `JPEGTables` flow).
///
/// Data without a readable header is raised (see [`unreadable_header`]), and
/// `JPEG_SUSPENDED` says that the source is suspended.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_read_header(cinfo: *mut c_void, require_image: CBoolean) -> c_int {
    crate::unwind_guard!(raise cinfo, JPEG_SUSPENDED, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return JPEG_SUSPENDED,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return JPEG_SUSPENDED,
        };

        // P4-104 (#468): upstream's entry guard (`jdapimin.c:278-281`) —
        // `jpeg_read_header` is legal only from `DSTATE_START` (fresh parse)
        // or `DSTATE_INHEADER` (suspension resume). Re-reading from READY,
        // STOPPING, or mid-decode raises `JERR_BAD_STATE` with the state as
        // the parameter, as stock does (measured: probes u1/u2 of the
        // #468 review — stock `err 21 parm 202/210`).
        if c.global_state != DSTATE_START && c.global_state != DSTATE_INHEADER {
            record_classic_error(
                &mut priv_state.last_error,
                "jpeg_read_header: improper call sequence",
                JERR_BAD_STATE,
                Some(c.global_state),
            )
            .raise(cinfo);
            return JPEG_SUSPENDED;
        }

        // P4-104 (#468): a fresh datastream's parse clears the EOI flag —
        // upstream clears `inputctl->eoi_reached` in `reset_input_controller`
        // when the next read begins, and nowhere else (finish and abort leave
        // it alone, which is what lets `jpeg_input_complete` stay TRUE after
        // a successful finish). `DSTATE_START` is the fresh-parse entry; an
        // `INHEADER` re-entry is a suspension resume of the same datastream.
        if c.global_state == DSTATE_START {
            priv_state.eoi_seen = false;
            // P4-97: `reset_marker_reader` runs here upstream, zeroing the
            // extraneous-byte count carried by the resync scan-forward
            // (`jdmarker.c:1276`).
            priv_state.resync_discarded_bytes = 0;
            // A new frame starts a new decode: nothing decoded or cropped for
            // the previous image on this handle may serve this one. After an
            // abort part-way through, the next image's reads used to be copied
            // the previous image's rows, which overran rows sized for this one
            // (P4-267).
            priv_state.drop_rows();
        }

        // P4-109 (#469): a stdio source reads lazily — the chunked drain
        // pulls through the caller's `FILE *` here, stopping at the chunk
        // containing the datastream's EOI so the stream position and any
        // trailing bytes behave as stock's chunked reader (oracle f1/f2).
        if priv_state.source.as_bytes().is_none() && !priv_state.stdio_file.is_null() {
            match stdio_drain_to_eoi(priv_state) {
                Ok(bytes) => {
                    priv_state.source = JpegSource::Owned(bytes);
                    // The finish, abort and tables-only sites that later
                    // drop this buffer first move the window off it
                    // (`retire_window_over_owned_source`); the table splice
                    // republishes it over the combined buffer.
                    publish_window_over_owned_source(priv_state);
                }
                Err(StdioDrainError::Empty) => {
                    invoke_error_exit(cinfo, JERR_INPUT_EMPTY);
                    return JPEG_SUSPENDED;
                }
                Err(StdioDrainError::CapExceeded) => {
                    // Same failure the caller-source bridge raises at its
                    // 256 MiB cap; the drain freed the accumulation
                    // before returning (longjmp runs no Rust destructor).
                    record_classic_error(
                        &mut priv_state.last_error,
                        "jpeg_read_header: stdio stream produced more than the \
                         256 MiB buffering cap without an EOI marker",
                        JERR_OUT_OF_MEMORY,
                        Some(OOM_CASE_SUSPENDED_BODY_CAP),
                    )
                    .raise(cinfo);
                    return JPEG_SUSPENDED;
                }
            }
        }

        // If `jpeg_mem_src` / `jpeg_stdio_src` were called, `priv_state.source`
        // is already populated. Otherwise — typical of Pillow's `_imaging.so`
        // and libtiff's libjpeg consumer, both of which install their own
        // `jpeg_source_mgr` directly — drain the caller-installed source
        // through its `fill_input_buffer` callback into an `Owned` buffer
        // so the rest of the decode path proceeds normally. The bridge
        // resumes across suspending retries via
        // `priv_state.bridge_partial`, so a non-blocking source feeding
        // bytes one chunk at a time eventually succeeds without losing
        // already-drained input.
        if priv_state.source.as_bytes().is_none() {
            // SAFETY: c is a live JpegDecompressPublic; if c.src is non-NULL,
            // the caller asserts it points at a libjpeg-ABI source manager.
            match unsafe { drain_caller_source_mgr(c, priv_state) } {
                Err(failure) => {
                    // The 256 MiB cap. Raised here, where `c` and
                    // `priv_state` are locals rather than protected arguments
                    // (P4-302); nothing below touches the object again.
                    failure.raise(cinfo);
                    return JPEG_SUSPENDED;
                }
                Ok(Some(drained)) => {
                    priv_state.source = JpegSource::Owned(drained);
                }
                Ok(None) => {
                    // The source manager suspended (`fill_input_buffer` → FALSE)
                    // before EOI. P4-13: if the bytes drained so far already
                    // contain a complete header (through the first SOS), promote
                    // to `JPEG_HEADER_OK` now and let `jpeg_consume_input` drive
                    // the remaining body in lock-step with the suspending source.
                    // Otherwise leave the partial parked in `bridge_partial` and
                    // fall through to `JPEG_SUSPENDED` (header not yet complete).
                    // Non-suspending sources never return `None` here, so libtiff
                    // / djpeg / `mem_src` keep the original fully-buffered path.
                    match scan_next_boundary(
                        &priv_state.bridge_partial,
                        priv_state.body_scan_cursor,
                    ) {
                        MarkerBoundary::Sos(sos_end) => {
                            let prefix: Vec<u8> = std::mem::take(&mut priv_state.bridge_partial);
                            priv_state.source = JpegSource::Owned(prefix);
                            priv_state.body_incomplete = true;
                            priv_state.body_scan_cursor = sos_end;
                            priv_state.eoi_seen = false;
                            // Upstream sets input_scan_number to 1 once the first SOS
                            // is reached; mirror that so a buffered-image consumer
                            // reads a correct scan index (jpeg_consume_input bumps it
                            // per subsequent SOS).
                            c.input_scan_number = 1;
                        }
                        MarkerBoundary::NeedMore(resume) => priv_state.body_scan_cursor = resume,
                        MarkerBoundary::Eoi(_) => {}
                    }
                }
            }
        }

        let raw_bytes: &[u8] = match priv_state.source.as_bytes() {
            Some(b) if b.len() >= 2 => b,
            whole => {
                let start: &[u8] = whole.unwrap_or(&priv_state.bridge_partial);
                let no_jpeg: bool = start.len() >= 2 && !start.starts_with(&[0xFF, 0xD8]);
                if whole.is_some() || no_jpeg {
                    let (code, [parm0, parm1]) = unreadable_header(start);
                    priv_state.last_error =
                        CString::new("jpeg_read_header: no JPEG data").unwrap_or_default();
                    invoke_error_exit_parm2(cinfo, code, parm0, parm1);
                    return JPEG_SUSPENDED;
                }
                priv_state.last_error =
                    CString::new("jpeg_read_header: no JPEG source attached").unwrap_or_default();
                // Mid-header suspension: upstream sits in `DSTATE_INHEADER`
                // until the resume (`jdapimin.c` via `consume_markers`).
                c.global_state = DSTATE_INHEADER;
                return JPEG_SUSPENDED;
            }
        };

        // Tables-only abbreviated datastream (libjpeg.txt §6) detection.
        // libtiff's COMPRESSION_JPEG path calls `jpeg_read_header` on its
        // `JPEGTables` blob first (SOI + DQT/DHT + EOI, no SOF/SOS), expects
        // `JPEG_HEADER_TABLES_ONLY` (= 2), and *then* re-points the source
        // manager at strip data and calls `jpeg_read_header` again to parse
        // the actual image header — which is missing tables that the strip
        // data inherits from the cached `JPEGTables`. The shim emulates this
        // contract by stashing the tables-only bytes (minus the trailing EOI)
        // in `priv_state.tables_only_prefix` and splicing them in front of
        // the next strip's body so `Decoder::new` sees a single self-contained
        // JPEG.
        //
        // Detection runs on every fresh drain (not gated on
        // `tables_only_prefix.is_none()`) so a cinfo reused across multiple
        // images can refresh the cached tables on each new tables-only
        // datastream — stock libjpeg's `jpeg_read_header` accepts repeated
        // tables-only reads and updates the cached tables in place. After
        // detection we reset `priv_state.source` to `None` so the next
        // `jpeg_read_header` call re-drains the caller's source manager and
        // picks up the strip bytes libtiff has now installed.
        if let Some(prefix) = detect_tables_only(raw_bytes) {
            // libjpeg.txt §6 / jdapimin.c::jpeg_read_header: when the
            // caller passed `require_image = TRUE`, a tables-only blob is
            // *not* a valid response — invoke `error_exit` with
            // `JERR_NO_IMAGE` (upstream code 53 at `JPEG_LIB_VERSION=80`,
            // verified empirically against the submodule's `jerror.h`).
            // A `setjmp`/`longjmp` consumer recovers; a default handler
            // aborts. The cached prefix is *not* updated in this branch
            // because the consumer asked for an image and we're delivering
            // the documented error.
            if require_image != 0 {
                priv_state.last_error = CString::new(
                    "jpeg_read_header: JERR_NO_IMAGE — caller passed require_image=TRUE \
                 but the input is a tables-only abbreviated datastream",
                )
                .unwrap_or_default();
                invoke_error_exit(cinfo, JERR_NO_IMAGE);
                // Defensive return if a non-conforming handler returns
                // without longjmp-ing (violates the libjpeg contract).
                return JPEG_SUSPENDED;
            }
            priv_state.tables_only_prefix = Some(prefix);
            // Stock's window now sits just past the tables' EOI, where the
            // next `jpeg_read_header` parses the image from (P4-164 gap 1).
            retire_window_over_owned_source(priv_state);
            priv_state.source = JpegSource::None;
            // Upstream's `consume_markers` reaches the tables-only EOI and
            // sets `eoi_reached` before `jpeg_read_header`'s abort, and the
            // flag survives the abort — `jpeg_input_complete` answers TRUE
            // right after a tables-only parse (measured: probes p1/s5 of
            // the #468 review, stock `complete 1`). P4-104 (#468).
            priv_state.eoi_seen = true;
            priv_state.last_error = CString::new("No error").unwrap_or_default();
            return JPEG_HEADER_TABLES_ONLY;
        }

        // If we have a stashed tables-only prefix and the new input starts
        // with SOI, splice them so `Decoder::new` sees the tables + image
        // as one stream. The splice is unconditional on prefix presence —
        // libjpeg's table-replacement contract is "the most recent table
        // in source order wins for each `(class, destination)` slot", so
        // an image carrying its own DQT/DHT (a "partial abbreviated"
        // image, or even a fully self-contained JPEG run on a cinfo with
        // a stale prefix) simply overrides whatever the cached prefix
        // installed — no incorrect-decode risk. We persist the spliced
        // bytes back into `priv_state.source` so the rest of the decode
        // path (`jpeg_start_decompress`, `jpeg_read_raw_data`, …) reads
        // from the unified stream.
        let needs_splice: bool = priv_state.tables_only_prefix.is_some()
            && raw_bytes.len() >= 2
            && raw_bytes[0] == 0xFF
            && raw_bytes[1] == 0xD8;
        if needs_splice {
            // `raw_bytes` borrows from `priv_state.source.as_bytes()`. We're
            // about to replace that backing buffer, so build the combined
            // Vec first via owned copies; then assign.
            let prefix_clone: Vec<u8> = priv_state.tables_only_prefix.as_deref().unwrap().to_vec();
            let strip_body: Vec<u8> = raw_bytes[2..].to_vec();
            let mut combined: Vec<u8> = Vec::with_capacity(prefix_clone.len() + strip_body.len());
            combined.extend_from_slice(&prefix_clone);
            combined.extend_from_slice(&strip_body);
            // The drained buffer the window may lie over is freed by this
            // assignment; keep the window over the datastream the decode
            // now reads (P4-164 gap 1).
            let window_moves: bool = window_over_owned_source(priv_state);
            priv_state.source = JpegSource::Owned(combined);
            if window_moves {
                publish_window_over_owned_source(priv_state);
            }
        }
        // P4-13: re-derive the body scan cursor from the FINAL source buffer.
        // If a tables-only prefix was spliced in just above, the first-SOS
        // offset shifted by `prefix.len() - 2`; recomputing here keeps the
        // incremental drain resuming at the real entropy start regardless of
        // splicing. A no-op for the common (no-splice) case — same offset.
        if priv_state.body_incomplete {
            if let Some(sos_end) = priv_state.source.as_bytes().and_then(find_first_sos) {
                priv_state.body_scan_cursor = sos_end;
            }
        }
        let src_bytes: &[u8] = match priv_state.source.as_bytes() {
            Some(b) if b.len() >= 2 => b,
            _ => {
                priv_state.last_error =
                    CString::new("jpeg_read_header: no JPEG source after splice")
                        .unwrap_or_default();
                // Mid-header suspension, as above.
                c.global_state = DSTATE_INHEADER;
                return JPEG_SUSPENDED;
            }
        };
        // P4-13: when the body is still being drained from a suspending source,
        // the buffered prefix ends just after the first SOS header (no entropy /
        // EOI). Append a synthetic EOI for header parsing only, so `read_markers`
        // terminates cleanly after recording the frame header instead of erroring
        // on truncation — a progressive stream otherwise scans past SOS-1 hunting
        // for more scans and hits end-of-buffer. The actual pixel decode later
        // runs on the complete (real-EOI) buffer, never this synthetic one. All
        // public header fields come from markers before SOS-1, so they are exact.
        let ends_with_eoi: bool = src_bytes.len() >= 2
            && src_bytes[src_bytes.len() - 2] == 0xFF
            && src_bytes[src_bytes.len() - 1] == 0xD9;
        let needs_synthetic_eoi: bool = priv_state.body_incomplete && !ends_with_eoi;
        let parse_holder: Vec<u8> = if needs_synthetic_eoi {
            // Parse exactly the through-SOS prefix (everything up to the first
            // byte of scan-1 entropy, `body_scan_cursor`) plus the synthetic
            // EOI — never the partial entropy bytes that may have arrived before
            // the source suspended. All header fields precede SOS-1, so this is
            // sufficient, and it keeps the parse input independent of entropy
            // content. `priv_state.source` still holds every drained byte for
            // the eventual decode; only this temporary parse copy is truncated.
            let end: usize = priv_state.body_scan_cursor.min(src_bytes.len());
            let mut v: Vec<u8> = Vec::with_capacity(end + 2);
            v.extend_from_slice(&src_bytes[..end]);
            v.extend_from_slice(&[0xFF, 0xD9]);
            v
        } else {
            Vec::new()
        };
        let bytes: &[u8] = if needs_synthetic_eoi {
            &parse_holder
        } else {
            src_bytes
        };

        let parsed = match libjpeg_turbo_rs::Decoder::new(bytes) {
            // `Decoder::new` looks for all scans of a file with several, so it
            // fails if the file is cut off or damaged behind the first SOS.
            // Upstream's `jpeg_read_header` reads no further than that, and the
            // calls that read the scans report the rest (P4-379).
            Err(_) => libjpeg_turbo_rs::Decoder::new_header_only(bytes, Default::default()),
            parsed => parsed,
        };
        let mut decoder: libjpeg_turbo_rs::Decoder<'_> = match parsed {
            Ok(d) => d,
            Err(e) => {
                priv_state.last_error =
                    CString::new(format!("jpeg_read_header: {e}")).unwrap_or_default();
                // Raised without the text of `e` and without the copies: a
                // handler that leaves with `longjmp` drops none of them.
                let (code, [parm0, parm1]) = unreadable_header(src_bytes);
                drop((e, parse_holder));
                invoke_error_exit_parm2(cinfo, code, parm0, parm1);
                return JPEG_SUSPENDED;
            }
        };
        // Re-parse with the per-cinfo marker save list so APP/COM markers
        // the caller asked for via `jpeg_save_markers` land in
        // `decoder.saved_markers()`. Stock libjpeg-turbo populates
        // `cinfo->marker_list` during `jpeg_read_header` before
        // `jpeg_read_coefficients` runs; downstream `transupp` callers
        // (stock `jpegtran -copy all <op>`) iterate that list to copy
        // ICC profiles and other APP markers across to dstinfo via
        // `jpeg_write_marker`. Without this re-parse the list stays empty
        // and `jcopy_markers_execute` finds nothing to forward, so the
        // ICC chunk on `monkey12.jpg` (and any APP/COM marker on other
        // fixtures) silently disappears in transcode output.
        let save_config: libjpeg_turbo_rs::MarkerSaveConfig =
            marker_save_to_config(&priv_state.marker_save);
        if !matches!(save_config, libjpeg_turbo_rs::MarkerSaveConfig::None) {
            decoder.save_markers(save_config);
        }

        let frame: &libjpeg_turbo_rs::FrameHeader = decoder.header();
        c.image_width = frame.width as JDimension;
        c.image_height = frame.height as JDimension;
        c.num_components = frame.components.len() as c_int;
        c.data_precision = frame.precision as c_int;
        c.progressive_mode = if frame.is_progressive { 1 } else { 0 };
        // Recorded for `jpeg_has_multiple_scans`: upstream's bit also covers
        // non-interleaved sequential streams, not just progressive ones.
        priv_state.has_multiple_scans = decoder.has_multiple_scans();
        priv_state.is_lossless = frame.is_lossless;

        // Populate JFIF presence + density from the parsed APP0 marker.
        // Stock libjpeg-turbo sets `cinfo.saw_JFIF_marker`,
        // `JFIF_{major,minor}_version`, and
        // `density_unit / X_density / Y_density` during
        // `jpeg_read_header`; without this, `jpegtran -copy all <op>`
        // paths that go through
        // `jpeg_copy_critical_parameters → materialize_foreign_coef_arrays`
        // (no `jpeg_start_decompress` call) miss the source's JFIF
        // metadata and emit defaults — flagged at session-stop after
        // 2f6683b. The follow-up codex review (round-13) tightened the
        // requirement to use the actual APP0 presence and version,
        // not a density-based heuristic, so the parser surfaces both.
        let density: &libjpeg_turbo_rs::DensityInfo = decoder.density();
        let density_unit_raw: u8 = match density.unit {
            libjpeg_turbo_rs::DensityUnit::Unknown => 0,
            libjpeg_turbo_rs::DensityUnit::Dpi => 1,
            libjpeg_turbo_rs::DensityUnit::Dpcm => 2,
        };
        c.density_unit = density_unit_raw;
        c.X_density = density.x;
        c.Y_density = density.y;
        let saw_jfif: bool = decoder.saw_jfif_marker();
        let (jfif_major, jfif_minor): (u8, u8) = decoder.jfif_version();
        c.saw_JFIF_marker = if saw_jfif { 1 } else { 0 };
        // Reset to libjpeg's per-datastream JFIF version default `(1, 1)`
        // before optionally overwriting with the parsed APP0 values.
        // Stock libjpeg installs this default at every SOI, so a
        // decompressor reused across a JFIF 1.02 image followed by a
        // no-APP0 image must observe `(1, 1)` on the second pass —
        // codex round-15 review caught this stale-state hazard.
        c.JFIF_major_version = 1;
        c.JFIF_minor_version = 1;
        if saw_jfif {
            c.JFIF_major_version = jfif_major;
            c.JFIF_minor_version = jfif_minor;
        }
        // libjpeg's `is_baseline` flag: TRUE if SOF0 was encountered. We
        // approximate by clearing it for progressive/lossless streams.
        c.is_baseline = if !frame.is_progressive && !frame.is_lossless {
            1
        } else {
            0
        };
        // Populate `arith_code` from the parsed SOF marker type.
        // SOF9/SOF10/SOF11 → arithmetic (1); SOF0/SOF1/SOF2/SOF3 → Huffman (0).
        c.arith_code = if decoder.is_arithmetic() { 1 } else { 0 };

        // Heuristic for jpeg_color_space matching libjpeg jdmarker:
        //   1 component     -> JCS_GRAYSCALE
        //   3 components    -> JCS_YCbCr (or JCS_RGB if Adobe APP14 says so)
        //   4 components    -> JCS_CMYK (or JCS_YCCK if Adobe APP14 says so)
        // The label still picks the common case, although the frame's own
        // classification is recorded below (publishing it is P4-99);
        // out_color_space below is the effective one anyway.
        c.jpeg_color_space = match frame.components.len() {
            1 => JCS_GRAYSCALE,
            3 => JCS_YCBCR,
            4 => JCS_CMYK,
            _ => JCS_UNKNOWN,
        };
        // The colour space upstream would publish, kept for the rules that
        // must not trust the label above (P4-267). `jpeg_color_space()` calls
        // every other component count YCbCr, where upstream says unknown.
        priv_state.header_color_space = c.jpeg_color_space;
        priv_state.frame_color_space = match frame.components.len() {
            1 | 3 | 4 => colorspace_to_jcs(decoder.jpeg_color_space()),
            _ => JCS_UNKNOWN,
        };
        set_default_decompress_parms(c);

        // Populate `comp_info[]` from FrameHeader components. The storage is
        // owned by `priv_state.comp_info_storage`; we hand out a raw pointer
        // to the vector's first element so real libjpeg callers can iterate.
        priv_state.comp_info_storage.clear();
        priv_state.comp_info_storage.reserve(frame.components.len());
        for (idx, comp) in frame.components.iter().enumerate() {
            priv_state.comp_info_storage.push(JpegComponentInfoPublic {
                component_id: comp.id as c_int,
                component_index: idx as c_int,
                h_samp_factor: comp.horizontal_sampling as c_int,
                v_samp_factor: comp.vertical_sampling as c_int,
                quant_tbl_no: comp.quant_table_index as c_int,
                dc_tbl_no: 0,
                ac_tbl_no: 0,
                width_in_blocks: 0,
                height_in_blocks: 0,
                dct_h_scaled_size: 8,
                dct_v_scaled_size: 8,
                downsampled_width: 0,
                downsampled_height: 0,
                component_needed: 1,
                mcu_width: 0,
                mcu_height: 0,
                mcu_blocks: 0,
                mcu_sample_width: 0,
                last_col_width: 0,
                last_row_height: 0,
                quant_table: std::ptr::null_mut(),
                dct_table: std::ptr::null_mut(),
            });
        }
        // P4-303 (#736) / P4-162: upstream publishes the frame geometry here,
        // at the first SOS, not at master selection. libtiff's raw read sizes
        // its rows from `width_in_blocks` without calling
        // `jpeg_calc_output_dimensions`.
        publish_initial_setup(c, &mut priv_state.comp_info_storage, priv_state.is_lossless);
        c.comp_info = if priv_state.comp_info_storage.is_empty() {
            std::ptr::null_mut()
        } else {
            priv_state.comp_info_storage.as_mut_ptr()
        };

        // Build `c.marker_list` from the saved APP/COM markers so stock
        // C consumers (the most important being `transupp::jcopy_markers_execute`
        // invoked by `jpegtran -copy all`) can iterate the source's
        // markers exactly as upstream libjpeg-turbo allows. The byte
        // payload is moved out of `decoder.saved_markers()` and stashed
        // in `marker_list_storage` so the cinfo's `marker_list` pointer
        // remains valid until `jpeg_destroy_decompress` runs.
        //
        // Null `c.marker_list` *before* clearing the backing storage so
        // there is never an instant where the cinfo exposes a pointer to
        // freed memory — even though only this thread can observe the
        // window, defensive ordering keeps the invariant local and
        // obvious to a future reader.
        populate_marker_list(c, priv_state, decoder.saved_markers().to_vec());

        // P4-104 (#468): a successful header parse lands on `DSTATE_READY`
        // — upstream's `jpeg_read_header` delegates to `jpeg_consume_input`,
        // whose first-SOS arm sets READY ("found SOS, ready for
        // start_decompress"), and our consume-driven path already does the
        // same. The direct call used to stop at `DSTATE_INHEADER`, so the
        // two entry points disagreed on an observable public field
        // (measured: classic_lifecycle_state_oracle d1, stock 202).
        c.global_state = DSTATE_READY;
        priv_state.last_error = CString::new("No error").expect("static");
        // Record that header parse completed so `jpeg_consume_input`
        // doesn't re-run the parser on subsequent polls and clobber
        // caller-set fields like `out_color_space` / `comp_info` /
        // `quantize_colors`.
        priv_state.header_parsed_ok = true;
        JPEG_HEADER_OK
    })
}

/// Rebuild `cinfo->marker_list` from the decoder's saved APP/COM markers,
/// honoring each marker's `jpeg_save_markers` `length_limit`. Backs the list
/// with `marker_list_storage` (boxed nodes, address-stable) and threads the
/// `next` pointers, so stock C consumers (e.g. `jcopy_markers_execute` from
/// `jpegtran -copy all`) can iterate them. Shared by `jpeg_read_header` (full
/// stream) and the P4-13 deferred decode (`ensure_decoded_deferred`), so a
/// suspending stream with markers after the first SOS preserves them too.
fn populate_marker_list(
    c: &mut JpegDecompressPublic,
    priv_state: &mut DecompressPrivate,
    saved: Vec<libjpeg_turbo_rs::SavedMarker>,
) {
    // Null `c.marker_list` *before* clearing the backing storage so the cinfo
    // never exposes a pointer into freed memory, even momentarily.
    c.marker_list = std::ptr::null_mut();
    priv_state.marker_list_storage.clear();
    for marker in saved {
        // `original_length` is the full body length; `data_length`/`data` are
        // truncated to `min(original_length, length_limit)` per the
        // `jpeg_save_markers` contract.
        let original_len: usize = marker.data.len();
        let limit: usize = priv_state
            .marker_save
            .limits
            .get(&marker.code)
            .copied()
            .map(|l| l as usize)
            .unwrap_or(usize::MAX);
        let truncated_len: usize = original_len.min(limit);
        let mut full: Vec<u8> = marker.data;
        full.truncate(truncated_len);
        full.extend_from_slice(&[0; MARKER_PADDING]);
        let payload: Box<[u8]> = full.into_boxed_slice();
        priv_state.marker_list_storage.push(Box::new(OwnedMarker {
            public: JpegMarkerStructPublic {
                next: std::ptr::null_mut(),
                marker: marker.code,
                original_length: original_len as c_uint,
                data_length: truncated_len as c_uint,
                data: std::ptr::null_mut(),
            },
            payload,
        }));
    }
    for node in priv_state.marker_list_storage.iter_mut() {
        node.public.data = node.payload.as_mut_ptr();
    }
    let len: usize = priv_state.marker_list_storage.len();
    if len > 1 {
        let next_ptrs: Vec<*mut JpegMarkerStructPublic> = priv_state
            .marker_list_storage
            .iter_mut()
            .skip(1)
            .map(|n| &mut n.public as *mut _)
            .collect();
        for (i, node) in priv_state.marker_list_storage.iter_mut().enumerate() {
            if i < next_ptrs.len() {
                node.public.next = next_ptrs[i];
            }
        }
    }
    c.marker_list = priv_state
        .marker_list_storage
        .first_mut()
        .map(|n| &mut n.public as *mut _)
        .unwrap_or(std::ptr::null_mut());
}

/// Re-parse the now-complete `priv_state.source` for saved APP/COM markers and
/// rebuild `cinfo->marker_list` (P4-13). `jpeg_read_header` only parsed the
/// through-SOS prefix for a suspending source, so any markers between scans
/// were not yet visible; once the body drain reaches EOI, every completion path
/// (`jpeg_consume_input`, `finish_body_drain`) calls this so non-scanline
/// consumers see the same marker list the non-suspending path produces. No-op
/// unless `jpeg_save_markers` / a marker processor is active. Mirrors the marker
/// setup in `jpeg_read_header` (`Decoder::new` → `save_markers` →
/// `saved_markers`).
fn rebuild_marker_list_from_source(
    c: &mut JpegDecompressPublic,
    priv_state: &mut DecompressPrivate,
) {
    let save_config: libjpeg_turbo_rs::MarkerSaveConfig =
        marker_save_to_config(&priv_state.marker_save);
    let saving_enabled: bool = !matches!(save_config, libjpeg_turbo_rs::MarkerSaveConfig::None)
        || !priv_state.marker_processors.is_empty();
    if !saving_enabled {
        return;
    }
    let bytes: Vec<u8> = match priv_state.source.as_bytes() {
        Some(b) if b.len() >= 2 => b.to_vec(),
        _ => return,
    };
    let mut decoder: libjpeg_turbo_rs::Decoder<'_> = match libjpeg_turbo_rs::Decoder::new(&bytes) {
        Ok(d) => d,
        Err(_) => return,
    };
    if !matches!(save_config, libjpeg_turbo_rs::MarkerSaveConfig::None) {
        decoder.save_markers(save_config);
    }
    let saved: Vec<libjpeg_turbo_rs::SavedMarker> = decoder.saved_markers().to_vec();
    populate_marker_list(c, priv_state, saved);
}

// ---------------------------------------------------------------------------
// `jpeg_start_decompress` — subtask #6.
// ---------------------------------------------------------------------------

/// Map a `J_COLOR_SPACE` int to the `PixelFormat` whose rows have its
/// layout, whatever the frame. Returns `None` for the spaces that name no
/// layout the decoder emits: `JCS_UNKNOWN` (the frame's own components, see
/// [`requested_format`]), `JCS_YCCK`, and values libjpeg does not define.
fn jcs_to_pixel_format(cs: c_int) -> Option<PixelFormat> {
    // J_COLOR_SPACE values per `jpeglib.h`: `JCS_EXT_RGB = 6` …
    // `JCS_EXT_ARGB = 15`, `JCS_RGB565 = 16`. Pillow's `_imaging.so` sets
    // `out_color_space = JCS_EXT_RGBX` (= 7) on decode so the decoder writes
    // 4-byte-stride RGB+padding straight into PIL's RGBA-shaped frame buffer.
    match cs {
        JCS_GRAYSCALE => Some(PixelFormat::Grayscale),
        JCS_RGB => Some(PixelFormat::Rgb),
        JCS_YCBCR => Some(PixelFormat::Rgb), // decoder converts YCbCr->RGB
        JCS_CMYK => Some(PixelFormat::Cmyk),
        // Extended color spaces (libjpeg-turbo only).
        6 /* JCS_EXT_RGB */ => Some(PixelFormat::Rgb),
        7 /* JCS_EXT_RGBX */ => Some(PixelFormat::Rgbx),
        8 /* JCS_EXT_BGR */ => Some(PixelFormat::Bgr),
        9 /* JCS_EXT_BGRX */ => Some(PixelFormat::Bgrx),
        10 /* JCS_EXT_XBGR */ => Some(PixelFormat::Xbgr),
        11 /* JCS_EXT_XRGB */ => Some(PixelFormat::Xrgb),
        12 /* JCS_EXT_RGBA */ => Some(PixelFormat::Rgba),
        13 /* JCS_EXT_BGRA */ => Some(PixelFormat::Bgra),
        14 /* JCS_EXT_ABGR */ => Some(PixelFormat::Abgr),
        15 /* JCS_EXT_ARGB */ => Some(PixelFormat::Argb),
        JCS_RGB565 => Some(PixelFormat::Rgb565),
        _ => None,
    }
}

/// The 8-bit rows one `jpeg_start_decompress` promised its caller: the size it
/// published, and the decoder settings that produce it.
#[derive(Clone, Copy)]
struct RowRequest {
    format: PixelFormat,
    scale: libjpeg_turbo_rs::ScalingFactor,
    /// `dither_mode`, which only `JCS_RGB565` output reads (`jdcolor.c`).
    dither_565: bool,
    width: usize,
    height: usize,
}

impl RowRequest {
    fn is_delivered_by(&self, image: &libjpeg_turbo_rs::Image) -> bool {
        image.width == self.width
            && image.height == self.height
            && image.pixel_format == self.format
    }
}

/// The part of upstream's `master_selection` (`jdmaster.c`) that decides what
/// a row is. It publishes the row of the caller's request, its size and
/// layout, and refuses, before anything is decoded, a request whose rows the
/// decoder does not deliver as published.
///
/// Nothing publishes them again until the next start, except a crop. A decode
/// that comes later, after a suspension or at the first read, must not: it
/// would undo what the caller has sized its rows from in between, and the
/// reads would then find their rows in order (P4-353).
///
/// The published row is the one a caller sizes its buffers from, and every
/// decode used to ignore part of the request. The 12/16-bit ones ignore the
/// colour space, the quantizer and the scale (P4-267); the 8-bit one ignored
/// the scale, `JCS_RGB565` and the quantizer, and answered a colour space it
/// did not know with packed RGB, so it wrote past rows sized as documented
/// (P4-353).
///
/// The refusals come in upstream's order: quantizer selection, then the colour
/// deconverter, which raw-data output does not have. `quantize_colors` with
/// 8-bit rows (P4-96) and raw-data output at another scale (P4-307, P4-102)
/// are this port's own gaps, which stock libjpeg-turbo honours.
///
/// Returns the refusal for the entry point to raise.
fn master_selection(
    c: &mut JpegDecompressPublic,
    priv_state: &mut DecompressPrivate,
) -> Result<(), RowRefusal> {
    // Upstream disables raw-data output and IDCT scaling for a lossless frame
    // before it computes the output dimensions, so a lossless start serves
    // scanlines whatever those fields asked for.
    if priv_state.is_lossless {
        c.raw_data_out = 0;
        c.scale_num = 1;
        c.scale_denom = 1;
    }
    calc_output_dimensions(c, priv_state.is_lossless);
    // The rows published here are new ones: nothing decoded or cropped before
    // them applies.
    priv_state.drop_rows();
    priv_state.raw_accepted = c.raw_data_out != 0;

    if c.quantize_colors != 0 && (c.raw_data_out != 0 || c.data_precision <= 8) {
        return Err(RowRefusal {
            code: JERR_NOTIMPL,
            parm: None,
            context: "jpeg_start_decompress: colour quantization is not implemented (P4-96)",
        });
    }
    if c.raw_data_out != 0 && idct_output_size(c.scale_num, c.scale_denom) != DCTSIZE {
        return Err(RowRefusal {
            code: JERR_NOTIMPL,
            parm: None,
            context: "jpeg_start_decompress: raw-data output is not scaled (P4-307)",
        });
    }
    if c.data_precision > 8 {
        // Raw-data output copies component planes, not rows, so it is left to
        // `jpeg12_read_raw_data`.
        if c.raw_data_out == 0 {
            let source: c_int = source_color_space(c, priv_state);
            if let Some(refusal) = high_precision_row_refusal(c, source) {
                return Err(refusal);
            }
        }
        return Ok(());
    }
    let format: PixelFormat = requested_format(c, priv_state)?;
    priv_state.row_request = Some(RowRequest {
        format,
        scale: scaling_factor(c.scale_num, c.scale_denom),
        dither_565: c.dither_mode != JDITHER_NONE,
        width: c.output_width as usize,
        height: c.output_height as usize,
    });
    // Raw-data output is not converted, so there is no delivered layout to
    // report: the caller's fields stand, as upstream leaves them.
    if c.raw_data_out == 0 {
        publish_row_layout(c, format);
    }
    Ok(())
}

/// The pixel format that delivers the caller's `out_color_space` for this
/// frame, or the refusal of a request the decoder does not deliver.
///
/// Upstream's `jinit_color_deconverter` (`jdcolor.c`) refuses with
/// `JERR_CONVERSION_NOTIMPL` what it cannot convert, and so does this. The
/// format decides how many bytes a pixel of the row takes, so there is no
/// "closest" one to fall back to: packed RGB in answer to `JCS_UNKNOWN` wrote
/// three bytes a pixel into the one-byte rows of a grayscale image (P4-353).
///
/// `JCS_UNKNOWN` for both `jpeg_color_space` and `out_color_space` asks for
/// the frame's own components, and libtiff sets both to read every JPEG strip
/// that is not to be converted. Their number is the frame's, so the rows are
/// the decoder's native ones. For a YCbCr-coded frame those are converted
/// samples where upstream returns the stored ones, as `JCS_YCbCr` is today
/// (P4-99). They have to stay so until the compressor honours
/// `jpeg_color_space` (P4-93): it converts what libtiff wants stored as it is,
/// and only this conversion turns those files back. A YCCK-coded one, whose native rows would be converted too, was
/// never served four samples a pixel and is refused.
///
/// Served beyond upstream, as before: the RGB family from CMYK and YCCK, and
/// from lossless grayscale (P4-64).
fn requested_format(
    c: &JpegDecompressPublic,
    priv_state: &DecompressPrivate,
) -> Result<PixelFormat, RowRefusal> {
    let components: c_int = c.num_components;
    let native: PixelFormat = match components {
        1 => PixelFormat::Grayscale,
        3 => PixelFormat::Rgb,
        4 => PixelFormat::Cmyk,
        _ => {
            return Err(RowRefusal {
                code: JERR_NOTIMPL,
                parm: None,
                context: "jpeg_start_decompress: the decoder handles 1, 3 or 4 components",
            })
        }
    };
    // Raw-data output has no deconverter, and ignores the colour space.
    if c.raw_data_out != 0 {
        return Ok(native);
    }
    let lossless: bool = priv_state.is_lossless;
    let format: Option<PixelFormat> = match c.out_color_space {
        // From grayscale, YCbCr or RGB; lossless samples are not converted.
        JCS_GRAYSCALE if components == 4 || (lossless && components != 1) => None,
        JCS_RGB565 if components == 4 || lossless => None,
        JCS_CMYK if components != 4 => None,
        JCS_UNKNOWN
            if c.jpeg_color_space == JCS_UNKNOWN && priv_state.frame_color_space != JCS_YCCK =>
        {
            Some(native)
        }
        requested => jcs_to_pixel_format(requested),
    };
    format.ok_or(RowRefusal {
        code: JERR_CONVERSION_NOTIMPL,
        parm: None,
        context: "jpeg_start_decompress: the decoder cannot deliver this output colour space",
    })
}

/// The state `jpeg_start_decompress` leaves behind, per `jdapistd.c:170`:
///
/// ```c
/// cinfo->global_state = cinfo->raw_data_out ? DSTATE_RAW_OK : DSTATE_SCANNING;
/// ```
///
/// P4-104: the shim published `DSTATE_SCANNING` unconditionally, so a consumer
/// that had asked for raw-data output and then inspected `global_state` was
/// told the decompressor was in the *scanline* mode it had explicitly opted
/// out of.
fn started_decompress_state(c: &JpegDecompressPublic) -> c_int {
    if c.raw_data_out != 0 {
        DSTATE_RAW_OK
    } else {
        DSTATE_SCANNING
    }
}

/// Eagerly decode the image so `jpeg_read_scanlines` can serve rows out
/// of a backing buffer. Returns TRUE on success (libjpeg contract: never
/// returns FALSE except when suspending via a nonblocking source).
///
/// The first call, from the state `jpeg_read_header` leaves, settles what a
/// row is: it publishes the output dimensions of the caller's request, decodes
/// exactly those rows, and refuses through `error_exit` a request the decoder
/// does not deliver (see [`master_selection`]). A call after a suspension
/// continues with the request the first one accepted. Every other state is an
/// improper call and raises `JERR_BAD_STATE`, as upstream does.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_start_decompress(cinfo: *mut c_void) -> CBoolean {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return 0,
        };

        // Upstream's dispatch (`jdapistd.c` `jpeg_start_decompress`): master
        // selection runs once, in `DSTATE_READY`, before the buffered-image
        // early return and before any input is absorbed; `DSTATE_PRELOAD`
        // continues a start that suspended after it. (Upstream's third legal
        // state, `DSTATE_PRESCAN`, is a dummy output pass for two-pass
        // quantization, which this shim never enters.)
        //
        // Anything else used to decode again: a second start while rows were
        // being read rewound them and republished the full width over a crop
        // the caller had sized its rows from, and a start before the header
        // decoded an image nobody had described (P4-298).
        //
        // The refusals come before the over-budget check, as upstream's do
        // (`realize_virt_arrays` runs at the end of master selection, after
        // the quantizer and the deconverter are chosen).
        let refusal: Option<RowRefusal> = match c.global_state {
            DSTATE_READY => master_selection(c, priv_state).err(),
            DSTATE_PRELOAD => None,
            state => Some(RowRefusal {
                code: JERR_BAD_STATE,
                parm: Some(state),
                context: "jpeg_start_decompress: improper call sequence",
            }),
        };
        if let Some(refusal) = refusal {
            record_classic_error(
                &mut priv_state.last_error,
                refusal.context,
                refusal.code,
                refusal.parm,
            )
            .raise(cinfo);
            return 0;
        }

        // P4-13: the body is still draining from a suspending source.
        if priv_state.body_incomplete {
            if c.buffered_image != 0 {
                // Buffered-image mode: the caller drives `jpeg_consume_input` to
                // drain the body before reading pixels. The output dimensions are
                // published; the (buffered) pixel decode is deferred until the
                // body is complete — `jpeg_read_scanlines` materialises
                // `priv_state.decoded` from the accepted `row_request` once
                // `jpeg_consume_input` has reached EOI.
                c.output_scanline = 0;
                // Deliberately *not* `started_decompress_state`. Upstream's
                // buffered-image branch returns early with `DSTATE_BUFIMAGE`
                // (`jdapistd.c:60-63`) and never reaches the
                // `raw_data_out ? RAW_OK : SCANNING` line at :170. This shim
                // publishes SCANNING here instead, and the buffered arms of
                // `jpeg_finish_decompress` / `jpeg_start_output` /
                // `jpeg_finish_output` recognise the mode from that state
                // plus `buffered_image` (P4-104, #468). Publishing
                // `DSTATE_BUFIMAGE` properly is the residue P4-104's closure
                // handed to P4-13. Routing it through the raw-data helper
                // would have made it publish a third value that is neither
                // upstream's nor the intended one.

                c.global_state = DSTATE_SCANNING;
                return 1;
            }
            // Non-buffered mode with a suspending source: finish draining the
            // whole body to EOI now, resuming the live source manager. If it
            // suspends, report suspension (return FALSE) so the caller refills
            // and retries — matching upstream's multi-scan PRELOAD behaviour.
            //
            // Publish `DSTATE_PRELOAD` *before* that drain, because the drain
            // is where suspension happens and the state a suspended caller is
            // left in decides what it may call next. Upstream leaves READY at
            // `jdapistd.c:65`, before the absorb loop that can return FALSE,
            // and `jpeg_consume_input` keeps draining from PRELOAD
            // (`jdapimin.c:346-353`) while it refuses to advance from READY.
            // Leaving READY here would strand a caller that resumes by
            // polling `jpeg_consume_input`: it would take that function's
            // READY guard, report `REACHED_SOS` without consuming, and never
            // make progress no matter how many bytes arrive.
            c.global_state = DSTATE_PRELOAD;
            match finish_body_drain(c, priv_state) {
                Ok(true) => {}
                Ok(false) => return 0,
                Err(failure) => {
                    failure.raise(cinfo);
                    return 0;
                }
            }
            // Source is now complete; fall through to the normal decode path.
        }

        // P4-14 (#467): stock refuses over-budget decodes at
        // `jpeg_start_decompress` with `JERR_NO_BACKING_STORE` — checked
        // before the precision dispatch below so 12/16-bit streams are
        // bounded the same way (upstream's 12-bit build shares
        // `realize_virt_arrays`, `jdmaster.c:720-725`).
        let budget: Option<usize> = classic_decode_budget(c);
        let failure: Option<ClassicRaise> = match priv_state.source.as_bytes() {
            Some(bytes) => {
                classic_budget_refuses_start(bytes, budget, c.buffered_image != 0).then(|| {
                    record_classic_error(
                        &mut priv_state.last_error,
                        "jpeg_start_decompress: max_memory_to_use cannot hold the \
                         whole-image coefficient arrays",
                        crate::memmgr::JERR_NO_BACKING_STORE,
                        None,
                    )
                })
            }
            // P4-100: `FALSE` from `jpeg_start_decompress` means *source
            // suspension* in classic libjpeg, so a caller following the
            // documented contract would refill and retry forever. Having no
            // source at all is not suspension — report it.
            None => Some(record_classic_error(
                &mut priv_state.last_error,
                "jpeg_start_decompress: no source manager is installed",
                JERR_NO_IMAGE,
                None,
            )),
        };
        if let Some(failure) = failure {
            failure.raise(cinfo);
            return 0;
        }

        // Fast path for high-precision streams (12/16 bit). The 8-bit
        // `Decoder` would silently succeed and then overwrite
        // `data_precision`, `output_components`, etc. with 8-bit values,
        // which misroutes djpeg's precision-dispatched decode loop. The
        // actual decode happens lazily in `jpeg12_read_scanlines` /
        // `jpeg16_read_scanlines` / `jpeg12_read_raw_data`.
        //
        // Master selection published the output dimensions, so the 12-bit
        // raw-data path doesn't depend on the caller having
        // invoked the optional `jpeg_calc_output_dimensions` helper. The
        // standard libjpeg sequence — `jpeg_read_header`; tweak params;
        // `jpeg_start_decompress`; `jpeg12_read_raw_data` — would otherwise
        // leave `output_width / output_height` at zero, which would
        // short-circuit the EOF check at the top of `jpeg12_read_raw_data`
        // (codex review of f0dc137). `max_v_samp_factor` and
        // `min_DCT_v_scaled_size` are `jpeg_read_header`'s since P4-303.
        if c.data_precision > 8 {
            c.output_scanline = 0;
            c.global_state = started_decompress_state(c);
            // Upstream's multi-scan startup absorbs the entire datastream
            // in its PRELOAD loop (`jdapistd.c`), so `eoi_reached` is TRUE
            // the moment start returns; single-scan startup absorbs only
            // into the first scan, and buffered-image startup returns
            // before absorbing (P4-104, #468).
            if priv_state.has_multiple_scans && c.buffered_image == 0 {
                priv_state.eoi_seen = true;
            }
            priv_state.last_error = CString::new("No error").expect("static");
            return 1;
        }

        if let Err(failure) = decode_requested_rows(c, priv_state, "jpeg_start_decompress") {
            // P4-100: a malformed stream is not source suspension. Returning
            // FALSE with only a private string told a conforming caller
            // "refill and retry" about a stream that can never decode.
            failure.raise(cinfo);
            return 0;
        }
        c.output_scanline = 0;
        c.global_state = started_decompress_state(c);
        // libjpeg's `rec_outbuf_height` is typically 1..4; 2 matches the
        // commonly-observed value for H2V2-subsampled YCbCr streams (the
        // decoder processes 2 rows per iMCU), and 1 is a safe fallback.
        c.rec_outbuf_height = 1;

        // Upstream's multi-scan startup absorbs the entire datastream in its
        // PRELOAD loop (`jdapistd.c`), so `eoi_reached` is TRUE the moment
        // start returns; single-scan startup absorbs only into the first
        // scan, and buffered-image startup returns before absorbing
        // (P4-104, #468; pinned by
        // `progressive_start_decompress_leaves_input_complete`).
        if priv_state.has_multiple_scans && c.buffered_image == 0 {
            priv_state.eoi_seen = true;
        }

        priv_state.last_error = CString::new("No error").expect("static");
        1
    })
}

/// Build a [`MarkerSaveConfig`] from the set of per-code length limits
/// accumulated by `jpeg_save_markers`. A zero limit clears saving, so
/// we skip those entries when composing the final set.
///
/// Returns `None` if no markers are enabled. Returns `Specific(codes)`
/// otherwise. Per-marker body truncation is applied separately when building
/// `cinfo->marker_list` from `Image.saved_markers`, so the Rust library saves
/// the full marker body and the shim truncates to the requested `length_limit`.
fn marker_save_to_config(settings: &MarkerSaveSettings) -> libjpeg_turbo_rs::MarkerSaveConfig {
    let codes: Vec<u8> = settings
        .limits
        .iter()
        .filter_map(|(&code, &limit)| if limit > 0 { Some(code) } else { None })
        .collect();
    if codes.is_empty() {
        libjpeg_turbo_rs::MarkerSaveConfig::None
    } else {
        libjpeg_turbo_rs::MarkerSaveConfig::Specific(codes)
    }
}

/// The caller-set `cinfo->mem->max_memory_to_use`, or `None` when 0 or
/// negative (unlimited, upstream's `jpeg_mem_init` default) or when `mem` is
/// absent. Raw read — the memory-manager struct is caller-visible ABI.
fn classic_decode_budget(c: &JpegDecompressPublic) -> Option<usize> {
    if c.mem.is_null() {
        return None;
    }
    // SAFETY: `max_memory_to_use` sits at a fixed offset in the *public*
    // `struct jpeg_memory_mgr` (`jpeglib.h`: 11 method pointers, then the
    // two `long`s), so the read is valid for any conforming manager —
    // foreign or ours. The layout assertion in `memmgr.rs` pins the offset.
    let v: c_long = unsafe {
        std::ptr::addr_of!((*(c.mem as *const crate::memmgr::JpegMemoryMgr)).max_memory_to_use)
            .read()
    };
    if v > 0 {
        Some(v as usize)
    } else {
        None
    }
}

/// `sizeof(JBLOCK)`: 64 `JCOEF`s of 2 bytes at every precision
/// (`jmorecfg.h` — upstream's per-precision `sample_size` applies to
/// sample arrays, not coefficient arrays).
const JBLOCK_BYTES: u64 = 128;

/// One whole-image coefficient array's geometry, exactly as upstream
/// builds it: block counts per `initial_setup` (`jdinput.c:118-124`),
/// padded to the sampling factors and windowed by `access_rows` per the
/// coefficient controller's `request_virt_barray` call
/// (`jdcoefct.c:889-908` — `access_rows = v_samp_factor`, ×5 for
/// progressive streams because block smoothing may need the bigger
/// window, `:897-901`).
struct CoefArrayGeometry {
    /// `jround_up(width_in_blocks, h_samp_factor)` — `blocksperrow`.
    padded_width_in_blocks: u64,
    /// `jround_up(height_in_blocks, v_samp_factor)` — `rows_in_array`.
    padded_height_in_blocks: u64,
    /// The `maxaccess` row window.
    access_rows: u64,
}

/// The per-component whole-image coefficient arrays the decode would
/// realize, from header fields alone.
fn coef_array_geometries(frame: &libjpeg_turbo_rs::FrameHeader) -> Vec<CoefArrayGeometry> {
    const DCTSIZE: u64 = 8;
    let round_up = |a: u64, b: u64| -> u64 { a.div_ceil(b) * b };
    let max_h: u64 = frame
        .components
        .iter()
        .map(|comp| u64::from(comp.horizontal_sampling))
        .max()
        .unwrap_or(1)
        .max(1);
    let max_v: u64 = frame
        .components
        .iter()
        .map(|comp| u64::from(comp.vertical_sampling))
        .max()
        .unwrap_or(1)
        .max(1);
    frame
        .components
        .iter()
        .map(|comp| {
            let h: u64 = u64::from(comp.horizontal_sampling).max(1);
            let v: u64 = u64::from(comp.vertical_sampling).max(1);
            let width_in_blocks: u64 = (frame.width() as u64 * h).div_ceil(max_h * DCTSIZE);
            let height_in_blocks: u64 = (frame.height() as u64 * v).div_ceil(max_v * DCTSIZE);
            CoefArrayGeometry {
                padded_width_in_blocks: round_up(width_in_blocks, h),
                padded_height_in_blocks: round_up(height_in_blocks, v),
                access_rows: v * if frame.is_progressive { 5 } else { 1 },
            }
        })
        .collect()
}

/// P4-14 (#467): whether `jpeg_start_decompress` must refuse this decode
/// with `JERR_NO_BACKING_STORE`, exactly where and how upstream does.
///
/// Upstream consults `max_memory_to_use` in one place only:
/// `realize_virt_arrays` during `jpeg_start_decompress` master selection.
/// Whole-image coefficient arrays exist only for multi-scan streams —
/// progressive *or* non-interleaved sequential (`has_multiple_scans`,
/// `jdinput.c:153-156`) — and for any stream in buffered-image mode
/// (`jdmaster.c:720-725`, both precisions). Everything else is unbounded;
/// bounding baseline would refuse what stock accepts (measured:
/// classic_budget_oracle vs stock 3.1.4.1).
///
/// Two upstream properties shape the comparison (`jmemmgr.c:696-763`):
///
/// * `max_minheights` is clamped to at least 1 (`:753-762`), so a stream
///   whose **every** array fits one `maxaccess` window is realized in
///   full at ANY positive budget — even one below the arrays' footprint
///   (measured: stock accepts a 1-byte budget on 7 of 13 probed
///   geometries; the `short_progressive_tiny` oracle row pins it).
/// * Otherwise the quantity weighed is upstream's `maximum_space` — the
///   coefficient-array bytes only, **not** the native decoder's
///   whole-pipeline estimate, which counts output buffers and planes
///   upstream never charges to the budget and refused ordinary
///   progressive images stock accepts (~4.7× on 4:2:0 — review of
///   e492da9). Bisected against stock: our footprint equals upstream's
///   `maximum_space` to the byte on all 13 probed geometries.
///
/// Remaining looseness, recorded in P4-14's PARTIAL note: upstream's
/// *refusal* threshold sits above `maximum_space` for multi-window
/// streams (strip mechanics plus the `already_allocated` deduction of
/// `jpeg_mem_available`, `jmemnobs.c:66-78`), so between our threshold
/// and stock's we accept where stock refuses — the safe direction for a
/// coarser model.
fn classic_budget_refuses_start(bytes: &[u8], budget: Option<usize>, buffered_image: bool) -> bool {
    let Some(cap) = budget else {
        return false;
    };
    // A stream the header parse rejects takes the decode path's own error
    // reporting; the budget has nothing to say about it.
    let Ok(decoder) = libjpeg_turbo_rs::Decoder::new(bytes) else {
        return false;
    };
    if !(buffered_image || decoder.has_multiple_scans()) {
        return false;
    }
    let arrays: Vec<CoefArrayGeometry> = coef_array_geometries(decoder.header());
    if arrays
        .iter()
        .all(|a| a.padded_height_in_blocks.div_ceil(a.access_rows) <= 1)
    {
        return false;
    }
    let footprint: u64 = arrays
        .iter()
        .map(|a| a.padded_width_in_blocks * a.padded_height_in_blocks * JBLOCK_BYTES)
        .sum();
    footprint > cap as u64
}

/// Run `Decoder::decode_image()` for the rows `jpeg_start_decompress`
/// accepted, with the marker-save configuration.
///
/// A failure is the caller's to report. Decoding again without the request
/// would answer it with an image of another format or size (P4-353).
fn run_decoder_for_start(
    bytes: &[u8],
    request: RowRequest,
    save_config: libjpeg_turbo_rs::MarkerSaveConfig,
    processors: &std::collections::HashMap<u8, MarkerParserFn>,
) -> libjpeg_turbo_rs::Result<libjpeg_turbo_rs::Image> {
    let mut decoder: libjpeg_turbo_rs::Decoder<'_> = libjpeg_turbo_rs::Decoder::new(bytes)?;
    decoder.set_output_format(request.format);
    decoder.set_scale(request.scale);
    decoder.set_dither_565(request.dither_565);
    // Always enable marker capture when processors are registered — the
    // Rust `set_marker_processor` API is called after-the-fact via a
    // closure that inspects `Image.saved_markers`.
    let has_processors: bool = !processors.is_empty();
    if has_processors {
        let mut codes: Vec<u8> = match &save_config {
            libjpeg_turbo_rs::MarkerSaveConfig::Specific(v) => v.clone(),
            _ => Vec::new(),
        };
        for &code in processors.keys() {
            if !codes.contains(&code) {
                codes.push(code);
            }
        }
        decoder.save_markers(libjpeg_turbo_rs::MarkerSaveConfig::Specific(codes));
    } else {
        decoder.save_markers(save_config);
    }
    decoder.decode_image()
}

/// Decode the 8-bit rows `jpeg_start_decompress` accepted and keep them for
/// the reads: the start's own decode, and the one a suspending source
/// postpones to the first read ([`ensure_decoded_deferred`]).
///
/// The decoder's answer is held against the request before it is kept, because
/// the request is what the caller's rows were sized from. Whatever makes the
/// two differ (an option some decode path ignores, a frame that is not what
/// the header said), no read copies such rows (P4-353).
///
/// Returns the failure for the entry point to raise.
fn decode_requested_rows(
    c: &mut JpegDecompressPublic,
    priv_state: &mut DecompressPrivate,
    entry_point: &'static str,
) -> Result<(), ClassicRaise> {
    // No request: the start accepted this image at another precision and the
    // caller has changed `data_precision` since.
    let Some(request) = priv_state.row_request else {
        return Err(record_classic_error(
            &mut priv_state.last_error,
            entry_point,
            JERR_BAD_PRECISION,
            Some(c.data_precision),
        ));
    };
    let Some(bytes) = priv_state.source.as_bytes() else {
        return Err(record_classic_error(
            &mut priv_state.last_error,
            entry_point,
            JERR_NO_IMAGE,
            None,
        ));
    };
    // Prefer the `Decoder` path so saved markers and marker processors
    // set via `jpeg_save_markers` / `jpeg_set_marker_processor` are
    // actually observed. Build a marker save config from the recorded
    // per-code length limits.
    let save_config: libjpeg_turbo_rs::MarkerSaveConfig =
        marker_save_to_config(&priv_state.marker_save);
    let image: libjpeg_turbo_rs::Image =
        match run_decoder_for_start(bytes, request, save_config, &priv_state.marker_processors) {
            Ok(image) => image,
            Err(e) => {
                return Err(record_native_error(
                    &mut priv_state.last_error,
                    entry_point,
                    &e,
                ))
            }
        };
    if !request.is_delivered_by(&image) {
        return Err(record_classic_error(
            &mut priv_state.last_error,
            "the decoder delivered other rows than jpeg_start_decompress published",
            JERR_BUFFER_SIZE,
            None,
        ));
    }
    c.data_precision = image.precision as c_int;
    priv_state.decoded = Some(image);
    Ok(())
}

/// Publish the components of a row of `format` and the colour space they are
/// in.
fn publish_row_layout(c: &mut JpegDecompressPublic, format: PixelFormat) {
    if format == PixelFormat::Rgb565 {
        // As upstream publishes it: the label is all that tells the caller
        // that these three "components" are two bytes.
        c.out_color_space = JCS_RGB565;
        c.out_color_components = 3;
    } else {
        c.out_color_space = match format {
            PixelFormat::Grayscale => JCS_GRAYSCALE,
            PixelFormat::Cmyk => JCS_CMYK,
            _ => JCS_RGB,
        };
        c.out_color_components = format.bytes_per_pixel() as c_int;
    }
    c.output_components = c.out_color_components;
}

// ---------------------------------------------------------------------------
// `jpeg_read_scanlines` — subtask #7.
// ---------------------------------------------------------------------------

/// Materialise the deferred 8-bit pixel decode for the P4-13 buffered-image
/// path: when `jpeg_start_decompress` deferred decoding because the body was
/// still draining, run the decode it accepted now, on the complete source.
///
/// Returns `Ok(false)` while the body is incomplete, which is suspension, and
/// the failure for the entry point to raise if the decode failed.
fn ensure_decoded_deferred(
    c: &mut JpegDecompressPublic,
    priv_state: &mut DecompressPrivate,
) -> Result<bool, ClassicRaise> {
    if priv_state.decoded.is_some() {
        return Ok(true);
    }
    if priv_state.body_incomplete {
        return Ok(false);
    }
    decode_requested_rows(c, priv_state, "jpeg_read_scanlines")?;
    // P4-13: jpeg_read_header parsed only the through-SOS prefix, so
    // cinfo->marker_list holds only the pre-SOS markers. The deferred
    // full-stream decode saw any APP/COM markers that appear after the
    // first SOS too — rebuild the list from the complete set so the
    // suspending path preserves inter-scan metadata exactly like the
    // non-suspending path.
    let saved: Vec<libjpeg_turbo_rs::SavedMarker> = priv_state
        .decoded
        .as_ref()
        .map(|image| image.saved_markers.clone())
        .unwrap_or_default();
    populate_marker_list(c, priv_state, saved);
    Ok(true)
}

/// Copy up to `max_lines` rows from the already-decoded image into the
/// application's row-pointer array. Returns the number of rows copied.
///
/// `scanlines` is a `JSAMPARRAY` = `JSAMPLE **` (array of row pointers). Each
/// row pointer must point at `output_width * output_components` bytes, or
/// `output_width * 2` for `JCS_RGB565`: the row `jpeg_start_decompress`
/// publishes, narrowed by `jpeg_crop_scanline`.
///
/// As upstream does, data of another precision is refused with
/// `JERR_BAD_PRECISION` and a read outside `DSTATE_SCANNING`, so also one
/// after a refused start, with `JERR_BAD_STATE`. No read copies more than the
/// published row: if the caller has made it another than the decoded one, the
/// read is refused with `JERR_BUFFER_SIZE` before any row is written (P4-353).
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `scanlines` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_read_scanlines(
    cinfo: *mut c_void,
    scanlines: *mut *mut u8,
    max_lines: JDimension,
) -> JDimension {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return 0,
        };
        if let Some(refusal) = scanline_read_refusal(c, priv_state, 8, "jpeg_read_scanlines") {
            record_classic_error(
                &mut priv_state.last_error,
                refusal.context,
                refusal.code,
                refusal.parm,
            )
            .raise(cinfo);
            return 0;
        }
        if scanlines.is_null() || max_lines == 0 {
            return 0;
        }
        // P4-13: in buffered-image mode the pixel decode was deferred at
        // `jpeg_start_decompress` until `jpeg_consume_input` finished draining
        // the body. Materialise it now (once the body is complete).
        match ensure_decoded_deferred(c, priv_state) {
            Ok(true) => {}
            Ok(false) => return 0,
            Err(failure) => {
                failure.raise(cinfo);
                return 0;
            }
        }
        let image: &libjpeg_turbo_rs::Image = match priv_state.decoded.as_ref() {
            Some(img) => img,
            None => return 0,
        };
        // `jpeg_crop_scanline` operates in pixel units, so translate through
        // the pixel size. When no crop is active, we copy the full row.
        let bpp: usize = image.pixel_format.bytes_per_pixel();
        let row_bytes: usize = image.width * bpp;
        let window: CropWindow = crop_columns(priv_state.crop, image.width);
        let src_col_off: usize = window.x * bpp;
        let bytes_to_copy: usize = window.width * bpp;
        // The start and the crop publish exactly this row. Held against the
        // published fields all the same, because they are what the caller
        // sizes its rows from and they can change after the start: with
        // `jpeg_core_output_dimensions`, which has no state to be called in.
        if bytes_to_copy != published_row_bytes(c, image.pixel_format) {
            record_classic_error(
                &mut priv_state.last_error,
                "jpeg_read_scanlines: the decoded row is not the published one",
                JERR_BUFFER_SIZE,
                None,
            )
            .raise(cinfo);
            return 0;
        }

        let total_rows: JDimension = image.height as JDimension;
        let remaining: JDimension = total_rows.saturating_sub(c.output_scanline);
        let to_copy: JDimension = std::cmp::min(max_lines, remaining);
        if to_copy == 0 {
            return 0;
        }

        // SAFETY: the caller provides `max_lines` row pointers, each to a row
        // of the published size, which is `bytes_to_copy` (checked above).
        for i in 0..(to_copy as usize) {
            let dst: *mut u8 = unsafe { *scanlines.add(i) };
            if dst.is_null() {
                break;
            }
            let src_offset: usize = (c.output_scanline as usize + i) * row_bytes + src_col_off;
            let src: &[u8] = &image.data[src_offset..src_offset + bytes_to_copy];
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, bytes_to_copy);
            }
        }
        c.output_scanline += to_copy;
        to_copy
    })
}

/// The bytes of one row of `format` as the public fields describe it, which is
/// what a caller allocates. `JCS_RGB565` packs its three reported components
/// into two bytes a pixel.
fn published_row_bytes(c: &JpegDecompressPublic, format: PixelFormat) -> usize {
    let pixel_bytes: usize = match c.output_components {
        3 if format == PixelFormat::Rgb565 => 2,
        components => components.max(0) as usize,
    };
    c.output_width as usize * pixel_bytes
}

// ---------------------------------------------------------------------------
// `jpeg_finish_decompress` — subtask #8.
// ---------------------------------------------------------------------------

/// `jpeg_calc_output_dimensions(cinfo)`.
///
/// Mirrors `jdmaster.c`'s same-name routine: derives output width/height,
/// `out_color_components`, `output_components`, `rec_outbuf_height`, and,
/// for a lossy frame, `min_DCT_*_scaled_size` and the per-component
/// downsampled / scaled-DCT sizes from the header values already filled by
/// `jpeg_read_header`. A lossless frame keeps the sizes `jpeg_read_header`
/// published, as upstream's does.
///
/// Stock `wrppm.c`/`wrbmp.c`/`wrtarga.c` call this from
/// `jinit_write_*` *before* `jpeg_start_decompress`, so the output buffer
/// can be sized from `output_width * output_components`. We must not
/// require start_decompress to have run.
///
/// It must not have run, either. Once a start has settled the request, the
/// size of another one is not what the reads deliver, so upstream refuses the
/// call with `JERR_BAD_STATE` in every state but `DSTATE_READY`, and so does
/// this (P4-353).
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_calc_output_dimensions(cinfo: *mut c_void) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        // "Prevent application from calling me at wrong times" (`jdmaster.c`).
        if c.global_state != DSTATE_READY {
            record_classic_error(
                &mut priv_state.last_error,
                "jpeg_calc_output_dimensions: improper call sequence",
                JERR_BAD_STATE,
                Some(c.global_state),
            )
            .raise(cinfo);
            return;
        }
        calc_output_dimensions(c, priv_state.is_lossless);
    })
}

/// The body of [`jpeg_core_output_dimensions`]: the size of the image at the
/// caller's scale; lossless output is never scaled.
fn core_output_dimensions(c: &mut JpegDecompressPublic, lossless: bool) {
    c.output_width = output_dimension(c.image_width, c.scale_num, c.scale_denom, lossless);
    c.output_height = output_dimension(c.image_height, c.scale_num, c.scale_denom, lossless);
}

/// The body of [`jpeg_calc_output_dimensions`], for entry points that already
/// hold the decompressor and its private state: deriving a second `&mut` to
/// either from the raw pointer would invalidate theirs.
fn calc_output_dimensions(c: &mut JpegDecompressPublic, lossless: bool) {
    core_output_dimensions(c, lossless);

    // `jdmaster.c` `jpeg_calc_output_dimensions` recomputes each lossy
    // component's DCT scaled size and downsampled size (`:284-323`); the
    // sampling maxima and block counts stay as `jpeg_read_header` published
    // them (`publish_initial_setup`). A lossless frame keeps every value
    // `initial_setup` published: "jdinput.c has already initialized
    // DCT_scaled_size to DCTSIZE, and has computed unscaled
    // downsampled_width and downsampled_height" (`:330-331`).
    if !lossless && !c.comp_info.is_null() && c.num_components > 0 {
        let n: usize = c.num_components as usize;
        // SAFETY: `jpeg_read_header` points `comp_info` at
        // `DecompressPrivate::comp_info_storage`, which holds exactly
        // `num_components` entries and is not otherwise borrowed while this
        // runs; every caller reaches here from a C entry point whose contract
        // makes `cinfo` (and so `comp_info`) valid and unaliased.
        let comps: &mut [JpegComponentInfoPublic] =
            unsafe { std::slice::from_raw_parts_mut(c.comp_info, n) };
        // TODO(P4-307): upstream picks each component's IDCT scaled size from
        // `scale_num / scale_denom` here (`jpeg_core_output_dimensions` and
        // the `ssize` loop); the shim publishes the unscaled DCTSIZE, so a
        // scaled request reads unscaled sizes. Identical at 1/1, the only
        // scale a raw-data start accepts (`master_selection`).
        let block: c_int = DCTSIZE as c_int;
        c.min_DCT_h_scaled_size = block;
        c.min_DCT_v_scaled_size = block;
        let max_h: u64 = c.max_h_samp_factor.max(1) as u64;
        let max_v: u64 = c.max_v_samp_factor.max(1) as u64;
        for comp in comps.iter_mut() {
            comp.dct_h_scaled_size = block;
            comp.dct_v_scaled_size = block;
            // `jdiv_round_up(image_width * (h_samp_factor * DCT_scaled_size),
            // max_h_samp_factor * DCTSIZE)`. Unaligned: the samples the
            // component really has, not its block extent (P4-303).
            comp.downsampled_width = ceil_scaled(
                c.image_width,
                comp.h_samp_factor.max(0) as u64 * block as u64,
                max_h * DCTSIZE as u64,
            );
            comp.downsampled_height = ceil_scaled(
                c.image_height,
                comp.v_samp_factor.max(0) as u64 * block as u64,
                max_v * DCTSIZE as u64,
            );
        }
    }

    c.out_color_components = out_color_components(c.out_color_space, c.num_components);
    c.output_components = if c.quantize_colors != 0 {
        1
    } else {
        c.out_color_components
    };
    c.rec_outbuf_height = 1;
}

/// `jdinput.c` `initial_setup` (`:46-157`): the frame geometry upstream
/// publishes when `jpeg_read_header` reaches the first SOS, before any
/// `jpeg_calc_output_dimensions` or `jpeg_start_decompress`.
///
/// `libjpeg.txt` ("Raw (downsampled) image data", `:2924-2927` and
/// `:2976-2981`) tells a raw-data caller
/// to size its rows from `width_in_blocks` / `height_in_blocks`, and libtiff
/// reads them, and `max_v_samp_factor`, straight after
/// `jpeg_start_decompress` without the optional calc call. The shim used to
/// leave every one of these at 0 until `jpeg_calc_output_dimensions` ran,
/// which the 8-bit start called only for a buffered-image body still
/// draining, and the block counts at 0 for good (P4-303, #736; P4-162).
///
/// A lossless frame's data unit is one sample (`:52`), so its "blocks" are
/// samples and its DCT sizes are 1. Of `initial_setup`'s other outputs,
/// `lim_Se` is already 63 from `jpeg_CreateDecompress`, and `natural_order`
/// stays NULL (P4-310).
fn publish_initial_setup(
    c: &mut JpegDecompressPublic,
    comps: &mut [JpegComponentInfoPublic],
    lossless: bool,
) {
    let data_unit: u64 = if lossless { 1 } else { DCTSIZE as u64 };
    // `:79-92`: both maxima start at 1. The decoder has already refused a
    // factor outside 1..=4 (`JERR_BAD_SAMPLING` upstream).
    let max_h: c_int = comps
        .iter()
        .map(|comp| comp.h_samp_factor)
        .fold(1, c_int::max);
    let max_v: c_int = comps
        .iter()
        .map(|comp| comp.v_samp_factor)
        .fold(1, c_int::max);
    c.max_h_samp_factor = max_h;
    c.max_v_samp_factor = max_v;
    // `:95` and `:105`: `block_size` under `JPEG_LIB_VERSION >= 80`, and the
    // minimum DCT sizes the transcoder and the raw-data path read.
    c.block_size = data_unit as c_int;
    c.min_DCT_h_scaled_size = data_unit as c_int;
    c.min_DCT_v_scaled_size = data_unit as c_int;
    for comp in comps.iter_mut() {
        comp.dct_h_scaled_size = data_unit as c_int;
        comp.dct_v_scaled_size = data_unit as c_int;
        // `:119-124`: size in data units.
        comp.width_in_blocks = ceil_scaled(
            c.image_width,
            comp.h_samp_factor.max(0) as u64,
            max_h as u64 * data_unit,
        );
        comp.height_in_blocks = ceil_scaled(
            c.image_height,
            comp.v_samp_factor.max(0) as u64,
            max_v as u64 * data_unit,
        );
        // `:135-140`: size in samples, not rounded to a block.
        comp.downsampled_width = ceil_scaled(
            c.image_width,
            comp.h_samp_factor.max(0) as u64,
            max_h as u64,
        );
        comp.downsampled_height = ceil_scaled(
            c.image_height,
            comp.v_samp_factor.max(0) as u64,
            max_v as u64,
        );
    }
    // `:148-150`: fully interleaved MCU rows.
    c.total_iMCU_rows = ceil_scaled(c.image_height, 1, max_v as u64 * data_unit);
}

/// `jdiv_round_up(extent * numerator, denominator)` in `u64`, so no product
/// of a `JDIMENSION` and a sampling factor can wrap.
fn ceil_scaled(extent: JDimension, numerator: u64, denominator: u64) -> JDimension {
    (u64::from(extent) * numerator).div_ceil(denominator.max(1)) as JDimension
}

/// How many samples the IDCT makes of [`DCTSIZE`], 1 to 16, for the caller's
/// `scale_num` / `scale_denom`: the smallest that is no smaller than the
/// request (`jdmaster.c` `jpeg_core_output_dimensions`). Every pair of values
/// has an answer, `0/1` and `1/0` included.
///
/// Both the published dimensions and the decoder's factor come from this, so
/// they cannot disagree. Publishing the literal fraction did: at 9/16 a caller
/// was told 36 columns for a 64-pixel image that libjpeg makes 40 of (P4-353).
fn idct_output_size(scale_num: c_uint, scale_denom: c_uint) -> usize {
    libjpeg_turbo_rs::calc_output_dimensions(DCTSIZE, DCTSIZE, scale_num, scale_denom).0
}

/// The decoder's name for [`idct_output_size`]. It has one for each of the
/// sixteen sizes.
fn scaling_factor(scale_num: c_uint, scale_denom: c_uint) -> libjpeg_turbo_rs::ScalingFactor {
    let output_size: usize = idct_output_size(scale_num, scale_denom);
    libjpeg_turbo_rs::ScalingFactor::SUPPORTED
        .into_iter()
        .find(|factor| factor.block_size() == output_size)
        .unwrap_or_default()
}

/// One output dimension as [`jpeg_calc_output_dimensions`] publishes it.
///
/// Lossless output is never scaled: `jdmaster.c`'s
/// `jpeg_core_output_dimensions` hardwires "no scaling" for it, and master
/// selection resets `scale_num`/`scale_denom` to 1. Publishing the scaled
/// size there told a caller to size rows narrower than the lossless decode
/// writes them (P4-267).
fn output_dimension(
    image_dim: JDimension,
    scale_num: c_uint,
    scale_denom: c_uint,
    lossless: bool,
) -> JDimension {
    if lossless {
        return image_dim;
    }
    let output_size: u64 = idct_output_size(scale_num, scale_denom) as u64;
    ceil_scaled(image_dim, output_size, DCTSIZE as u64)
}

/// `out_color_components` for a requested colour space. Mirrors the
/// `rgb_pixelsize` table used by `jdmaster.c:341-365` so extended colour
/// spaces (`JCS_EXT_*`) land on the correct channel count: `JCS_EXT_RGB=6`,
/// `JCS_EXT_RGBX=7`, … `JCS_EXT_ARGB=15` per libjpeg-turbo's `jmorecfg.h`
/// enum order.
fn out_color_components(out_color_space: c_int, num_components: c_int) -> c_int {
    match out_color_space {
        JCS_GRAYSCALE => 1,
        JCS_RGB | JCS_YCBCR | JCS_RGB565 => 3,
        JCS_CMYK | JCS_YCCK => 4,
        6 | 8 => 3,                               // JCS_EXT_RGB / JCS_EXT_BGR
        7 | 9 | 10 | 11 | 12 | 13 | 14 | 15 => 4, // *X / X* / *A / A*
        _ => num_components,
    }
}

/// The colour space a native 12/16-bit decode delivers for a frame of
/// `components` components. `decompress_12bit` returns libjpeg's *default*
/// output colour space for the source (RGB for YCbCr or RGB, CMYK for CMYK or
/// YCCK, the stored samples otherwise); neither honours another request
/// (P4-98). `decompress_16bit` returns the stored samples, so this is right
/// for RGB- and CMYK-coded lossless frames only: a YCbCr- or YCCK-coded one
/// comes back unconverted for the default request, which upstream refuses for
/// lossless output (`jdcolor.c`). Whether the shim should refuse it too is
/// P4-64's open keep-or-align decision; the frame's own colour space is known
/// here ([`source_color_space`]), although the header still labels every
/// 3-component frame YCbCr and every 4-component frame CMYK (P4-99).
fn native_high_precision_color_space(components: usize) -> c_int {
    match components {
        1 => JCS_GRAYSCALE,
        3 => JCS_RGB,
        4 => JCS_CMYK,
        _ => JCS_UNKNOWN,
    }
}

/// The colour space upstream would convert from (`jdcolor.c` reads
/// `jpeg_color_space`): the caller's value if they changed it after
/// `jpeg_read_header`, as upstream honours, and otherwise the frame's
/// classification rather than the header's label, which calls every
/// 3-component frame YCbCr and every 4-component frame CMYK (P4-99).
///
/// A caller who writes the label itself back cannot be told from one who left
/// it alone, so on an RGB-coded frame a caller-declared `JCS_YCbCr` still
/// means RGB here, and on a YCCK-coded frame a caller-declared `JCS_CMYK`
/// still means YCCK, where upstream would take the caller at their word.
fn source_color_space(c: &JpegDecompressPublic, priv_state: &DecompressPrivate) -> c_int {
    if c.jpeg_color_space == priv_state.header_color_space {
        priv_state.frame_color_space
    } else {
        c.jpeg_color_space
    }
}

/// Whether the native decode of a frame of `components` components, coded in
/// `source` ([`source_color_space`]), is the request's `out_color_space`,
/// sample for sample.
///
/// Besides the native colour space itself: `JCS_EXT_RGB` is `JCS_RGB`'s
/// layout under another name, and a 16-bit (lossless) decode returns the
/// stored samples, which is upstream's null conversion (`out_color_space ==
/// jpeg_color_space`, `jdcolor.c`'s default arm): `JCS_YCbCr` from a
/// YCbCr-coded frame, `JCS_YCCK` from a YCCK-coded one, or both declared
/// `JCS_UNKNOWN` by the caller. `JCS_YCbCr` from an RGB-coded frame is not
/// one, and upstream refuses it.
///
/// The other RGB layouts (`JCS_EXT_BGR`, `JCS_EXT_RGBX`, ...) are refused
/// here although upstream reorders RGB samples into them; honouring them is
/// P4-98. So is a caller's `jpeg_color_space` override on 12-bit data:
/// `decompress_12bit` converts from the frame's own colour space whatever the
/// caller declared, and this predicate does not yet refuse that.
fn high_precision_decode_delivers(
    c: &JpegDecompressPublic,
    source: c_int,
    components: usize,
) -> bool {
    let native: c_int = native_high_precision_color_space(components);
    c.out_color_space == native
        || (native == JCS_RGB && c.out_color_space == JCS_EXT_RGB)
        || (c.data_precision == 16 && c.out_color_space == source)
}

/// Why a scanline read cannot deliver the request, with the upstream error
/// that reports it.
struct RowRefusal {
    code: c_int,
    parm: Option<c_int>,
    context: &'static str,
}

/// P4-267: `Some` when the row `jpeg_calc_output_dimensions` publishes for the
/// caller's request — the row a caller sizes its buffers from — is not the
/// row the native 12/16-bit decode delivers, or when the request asks for
/// samples that decode does not deliver.
///
/// The high-precision reads copy the native row verbatim: the frame's own
/// size and component count. So a request that narrows the published row
/// (`out_color_space` with fewer components, `quantize_colors`, IDCT scaling)
/// used to overrun every caller row. A request with the same row size but
/// other samples (`JCS_YCbCr` for RGB) is refused too, since returning RGB for
/// it would ignore the option.
///
/// The checks run in upstream's master-selection order: quantizer selection,
/// then the colour deconverter. Upstream quantizes only 8- and 12-bit samples
/// and refuses others with `JERR_BAD_PRECISION`; the 12-bit refusals of
/// quantization, colour conversion and scaling are this port's own gaps,
/// tracked by P4-98, where stock libjpeg-turbo honours the request.
fn high_precision_row_refusal(c: &JpegDecompressPublic, source: c_int) -> Option<RowRefusal> {
    if c.quantize_colors != 0 {
        return Some(if c.data_precision == 12 {
            RowRefusal {
                code: JERR_NOTIMPL,
                parm: None,
                context: "12-bit colour quantization is not implemented (P4-98)",
            }
        } else {
            RowRefusal {
                code: JERR_BAD_PRECISION,
                parm: Some(c.data_precision),
                context: "colour quantization supports only 8- and 12-bit samples",
            }
        });
    }
    let native_components: usize = c.num_components.max(0) as usize;
    let published_components: c_int = out_color_components(c.out_color_space, c.num_components);
    if !high_precision_decode_delivers(c, source, native_components)
        || published_components.max(0) as usize != native_components
    {
        return Some(RowRefusal {
            code: JERR_CONVERSION_NOTIMPL,
            parm: None,
            context: "high-precision decode cannot deliver this output colour space",
        });
    }
    // Any fraction libjpeg answers with the unscaled 8/8 IDCT (15/16, for
    // instance) is the native decode. Lossless output is never scaled, and its
    // start has reset the fraction to 1/1 (`master_selection`). One pixel is
    // the same at every smaller size too, but the samples of a larger image are
    // not, even where it keeps its size (7x7 at 7/8).
    let one_pixel: bool = [
        c.image_width,
        c.image_height,
        c.output_width,
        c.output_height,
    ] == [1; 4];
    if idct_output_size(c.scale_num, c.scale_denom) != DCTSIZE && !one_pixel {
        return Some(RowRefusal {
            code: JERR_NOTIMPL,
            parm: None,
            context: "12-bit IDCT scaling is not implemented (P4-98)",
        });
    }
    None
}

/// Free everything the cinfo's memory manager allocated under
/// `JPOOL_IMAGE`, i.e. the `jvirt_barray_ptr*` array slot, the
/// per-component `JVirtBarrayControl`s, and the populated block rows
/// that `jpeg_read_coefficients` (or transupp's
/// `jtransform_request_workspace`) requested.
///
/// Mirrors what stock libjpeg's `jpeg_abort` does for the decompress
/// side: walk the lifetime classes that aren't `JPOOL_PERMANENT` and
/// release them. We only release `JPOOL_IMAGE` here because that's
/// the only pool the decompress side touches in our shim today.
fn release_decompress_image_pool(cinfo: *mut c_void, mem_ptr: *mut c_void) {
    if mem_ptr.is_null() {
        return;
    }
    let mem: &memmgr::JpegMemoryMgr = unsafe { &*(mem_ptr as *const memmgr::JpegMemoryMgr) };
    if let Some(free_pool) = mem.free_pool {
        unsafe { free_pool(cinfo, memmgr::JPOOL_IMAGE) };
    }
}

/// Close out the decode pass. Returns TRUE unless suspended (which we
/// never do — the entire stream is present in memory).
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_finish_decompress(cinfo: *mut c_void) -> CBoolean {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };

        // P4-104 (#468): upstream's state guard (`jdapimin.c:404-417`),
        // measured by classic_lifecycle_state_oracle. SCANNING/RAW_OK in
        // non-buffered mode requires every row read — unread rows raise
        // `JERR_TOO_LITTLE_DATA` (d2). Buffered-image mode finishes without
        // a row check (rows are per-output-pass there); this shim publishes
        // SCANNING for that mode rather than BUFIMAGE (the P4-13 note at
        // `jpeg_start_decompress`), so `buffered_image` is consulted the
        // way upstream's `!cinfo->buffered_image` arm does. STOPPING is a
        // legal repeat after a suspension. Anything else — READY after a
        // bare header parse (d3), or START after a completed finish (d5) —
        // raises `JERR_BAD_STATE` with the state as the parameter.
        {
            let state: c_int = c.global_state;
            let buffered: bool = c.buffered_image != 0;
            let in_pass: bool = state == DSTATE_SCANNING || state == DSTATE_RAW_OK;
            if in_pass && !buffered {
                if c.output_scanline < c.output_height {
                    let priv_ptr: *mut c_void = decompress_private_of(c);
                    if let Some(priv_state) = unsafe { priv_from_ptr(priv_ptr) } {
                        record_classic_error(
                            &mut priv_state.last_error,
                            "jpeg_finish_decompress: not all scanlines were read",
                            JERR_TOO_LITTLE_DATA,
                            None,
                        )
                        .raise(cinfo);
                    }
                    return 0;
                }
            } else if !(in_pass && buffered) && state != DSTATE_STOPPING {
                let priv_ptr: *mut c_void = decompress_private_of(c);
                if let Some(priv_state) = unsafe { priv_from_ptr(priv_ptr) } {
                    record_classic_error(
                        &mut priv_state.last_error,
                        "jpeg_finish_decompress: improper call sequence",
                        JERR_BAD_STATE,
                        Some(state),
                    )
                    .raise(cinfo);
                }
                return 0;
            }
        }

        // Upstream's `jpeg_finish_decompress` ends with `jpeg_abort`, which
        // leaves `global_state = DSTATE_START` (`jdapimin.c`: "We can use
        // jpeg_abort to release memory and reset global_state"). STOPPING is
        // the state it passes *through* while draining to EOI, not the state a
        // caller observes afterwards.
        //
        // Pinned by `finish_decompress_resets_state_to_start`. `global_state`
        // is a public field consumers switch on, so this is observable
        // contract rather than internal bookkeeping.
        // Order matters, and it is observable: the `free_pool` callback the
        // cleanup below invokes is public, and upstream lets it see STOPPING —
        // and `term_source` runs after this assignment for the same reason
        // (`jdapimin.c` drains, then terms, all in STOPPING).
        c.global_state = DSTATE_STOPPING;

        // Upstream's drain loop suspends here when the source is still dry
        // (`jdapimin.c:418-421`, `return FALSE`). A still-draining P4-13
        // body is exactly that: report suspension so the caller refills and
        // retries — the repeat call re-enters through the STOPPING arm.
        // `term_source` and the cleanup must not run for a stream that has
        // not reached EOI.
        let priv_ptr: *mut c_void = decompress_private_of(c);
        if let Some(priv_state) = unsafe { priv_from_ptr(priv_ptr) } {
            if priv_state.body_incomplete {
                return 0;
            }
        }

        // Upstream calls `term_source` after draining to EOI
        // (`jdapimin.c:424`), exactly once per finish — its own sources
        // install a no-op term, and a caller-installed manager observes the
        // call (classic_lifecycle_state_oracle d4 counts it, and d5 pins
        // that a refused second finish does NOT call it again). The callback
        // may write through the cinfo, so the pointer it receives is derived
        // *from* the live `&mut` (a child of its borrow tag) rather than the
        // parent `cinfo` parameter — the same pattern the source-manager
        // bridge callbacks use, which keeps the later uses of `c` in the
        // cleanup below sound. (`let _ = c;` releases nothing — the wildcard
        // pattern binds nothing, proven by the #468 review with a standalone
        // program — so the derived-pointer form is the real rule.)
        let src_ptr: *mut JpegSourceMgr = c.src;
        if !src_ptr.is_null() {
            // SAFETY: `src` is the caller- or shim-installed manager; the
            // callback receives this cinfo, per the libjpeg contract.
            unsafe {
                let term: Option<unsafe extern "C" fn(*mut c_void)> = (*src_ptr).term_source;
                if let Some(term) = term {
                    term((c as *mut JpegDecompressPublic).cast::<c_void>());
                }
            }
        }
        // Drop the decoded image and any source bytes bridged from a
        // caller-installed `cinfo->src` so the next `jpeg_read_header` on
        // this handle re-runs the bridge against whatever new source the
        // caller installs. Without dropping `source`, a libjpeg-style
        // caller that reuses the same decompressor with a *different*
        // direct source manager would silently re-decode the previous
        // image's bytes.
        let priv_ptr: *mut c_void = decompress_private_of(c);
        if let Some(priv_state) = unsafe { priv_from_ptr(priv_ptr) } {
            // Among these the lazy raw-data caches: with a stale one the
            // `is_none()` guards of `jpeg_read_raw_data` /
            // `jpeg12_read_raw_data` would short-circuit on the previous
            // image's planes and copy stale rows (codex review of f0dc137).
            priv_state.drop_rows();
            // The window must not outlive the buffer: after finish stock's
            // stdio window is the unconsumed tail of the EOI's chunk, the
            // start of a following image (P4-164 gap 1, #742).
            retire_window_over_owned_source(priv_state);
            priv_state.source = JpegSource::None;
            priv_state.bridge_partial.clear();
            // A reuse path will re-call `jpeg_read_header` for the new
            // image; clear the flag so `jpeg_consume_input` doesn't
            // short-circuit.
            priv_state.header_parsed_ok = false;
            // P4-13 incremental-input state, reset for handle reuse.
            priv_state.body_incomplete = false;
            priv_state.body_scan_cursor = 0;
            // A finish that passed the state guard has drained the
            // datastream to EOI, and upstream's `jpeg_finish_decompress`
            // leaves `inputctl->eoi_reached` SET afterwards — the flag is
            // cleared only when the next datastream's parse begins
            // (P4-104, #468; pinned by
            // `input_stays_complete_after_finish_decompress`).
            priv_state.eoi_seen = true;
            // Reset the public scan counter too — the suspending path advances
            // it per SOS, and a reused handle decoding a new (e.g. mem_src)
            // image must not expose the previous image's scan count.
            c.input_scan_number = 0;
            // Drop the previous-image's parsed coefficients and unhook
            // the foreign `jvirt_barray_ptr*` from the global side
            // table. Without this, a `finish_decompress` → new
            // `mem_src` → new `read_header` → `read_coefficients` reuse
            // would short-circuit on the stale `coef_array_ptr` and
            // hand the second JPEG's caller the *first* JPEG's barrays
            // — caught by codex review of 809f52a.
            //
            // Also release the JPOOL_IMAGE allocations that backed the
            // old barray array (the `*mut JVirtBarrayControl` slots,
            // the per-component `JVirtBarrayControl`s, and the
            // populated block rows). Upstream `jpeg_finish_decompress`
            // reaches the same end state via `jpeg_abort` →
            // `free_pool(JPOOL_IMAGE)`; without this the next
            // `read_coefficients` on the same handle would re-allocate
            // a parallel set without ever freeing the first one,
            // ballooning memory across finish/reuse cycles — codex
            // round-8 review of b7f690d.
            if !priv_state.coef_array_ptr.is_null() {
                coef_unregister_array(priv_state.coef_array_ptr as *const c_void);
                priv_state.coef_array_ptr = std::ptr::null_mut();
                release_decompress_image_pool(cinfo, c.mem);
            }
            priv_state.coefficients = None;
            // Drop the previous-image saved-marker list so a reuse of
            // this cinfo for a different image cannot expose the old
            // image's APP/COM markers via `c.marker_list`. Stock
            // libjpeg-turbo reaches the same end state through `jpeg_abort
            // → free_pool(JPOOL_IMAGE)` in its finish path.
            c.marker_list = std::ptr::null_mut();
            priv_state.marker_list_storage.clear();
        }
        // Cleanup done; publish what a caller observes.
        if let Some(c) = unsafe { cinfo_mut(cinfo) } {
            c.global_state = DSTATE_START;
        }
        1
    })
}

// ---------------------------------------------------------------------------
// Test-only accessors (prefixed `jpeg_capi_test_*`) so tests do not have to
// depend on the exact byte offset of every field they check. These are
// intentionally NOT `jpeg_*` — they are internal helpers, but must be
// exported from the cdylib for dlopen-based tests to reach them.
// ---------------------------------------------------------------------------
/// # Safety
///
/// C ABI entry point. `cinfo`, `out_w`, `out_h`, `out_nc`, `out_cs` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_dimensions(
    cinfo: *mut c_void,
    out_w: *mut u32,
    out_h: *mut u32,
    out_nc: *mut c_int,
    out_cs: *mut c_int,
) {
    crate::unwind_guard!((), {
        if let Some(c) = unsafe { cinfo_mut(cinfo) } {
            // SAFETY: caller checked pointers.
            unsafe {
                if !out_w.is_null() {
                    *out_w = c.image_width;
                }
                if !out_h.is_null() {
                    *out_h = c.image_height;
                }
                if !out_nc.is_null() {
                    *out_nc = c.num_components;
                }
                if !out_cs.is_null() {
                    *out_cs = c.jpeg_color_space;
                }
            }
        }
    })
}
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_set_out_cs(cinfo: *mut c_void, cs: c_int) {
    crate::unwind_guard!((), {
        if let Some(c) = unsafe { cinfo_mut(cinfo) } {
            c.out_color_space = cs;
        }
    })
}
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_density_unit(cinfo: *mut c_void) -> c_int {
    crate::unwind_guard!(-1, {
        match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c.density_unit as c_int,
            None => -1,
        }
    })
}
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_x_density(cinfo: *mut c_void) -> c_int {
    crate::unwind_guard!(-1, {
        match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c.X_density as c_int,
            None => -1,
        }
    })
}
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_y_density(cinfo: *mut c_void) -> c_int {
    crate::unwind_guard!(-1, {
        match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c.Y_density as c_int,
            None => -1,
        }
    })
}

/// Read `cinfo->arith_code` after `jpeg_read_header`. Returns 1 for
/// arithmetic-coded streams, 0 for Huffman, -1 if `cinfo` is null.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_arith_code(cinfo: *mut c_void) -> c_int {
    crate::unwind_guard!(-1, {
        match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c.arith_code as c_int,
            None => -1,
        }
    })
}

/// Return `cinfo->marker_list` — the head of the saved-marker linked list
/// populated by `jpeg_read_header`. Tests use this to inspect the saved
/// bodies without hard-coding struct offsets.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_marker_list(
    cinfo: *mut c_void,
) -> *mut JpegMarkerStructPublic {
    crate::unwind_guard!(std::ptr::null_mut(), {
        match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c.marker_list,
            None => std::ptr::null_mut(),
        }
    })
}
/// # Safety
///
/// C ABI entry point. `cinfo`, `out_w`, `out_h`, `out_components`, `out_cs` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_output_dims(
    cinfo: *mut c_void,
    out_w: *mut u32,
    out_h: *mut u32,
    out_components: *mut c_int,
    out_cs: *mut c_int,
) {
    crate::unwind_guard!((), {
        if let Some(c) = unsafe { cinfo_mut(cinfo) } {
            unsafe {
                if !out_w.is_null() {
                    *out_w = c.output_width;
                }
                if !out_h.is_null() {
                    *out_h = c.output_height;
                }
                if !out_components.is_null() {
                    *out_components = c.output_components;
                }
                if !out_cs.is_null() {
                    *out_cs = c.out_color_space;
                }
            }
        }
    })
}

// ---------------------------------------------------------------------------
// Classic-decode extensions (FFI C1-1..C1-3).
//
// Each of the ~12 symbols below mirrors a libjpeg `jpeg_*` entry point
// that `djpeg`, Pillow and ImageMagick use after the basic read path.
// We intentionally implement them as thin ABI bridges that delegate to
// existing Rust `libjpeg_turbo_rs` APIs — if a feature is missing in
// the underlying Rust crate, this module records the gap via
// `last_error` and returns a neutral failure code (FALSE / 0 rows)
// rather than silently succeeding.
// ---------------------------------------------------------------------------

/// `jpeg_skip_scanlines(cinfo, num_lines) -> JDIMENSION`.
///
/// Advances the output row cursor by `num_lines` without copying pixels.
/// Returns the number of rows actually skipped (clamped to the remaining
/// image height). Mirrors libjpeg 8d+'s same-name API.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_skip_scanlines(
    cinfo: *mut c_void,
    num_lines: JDimension,
) -> JDimension {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        let total: JDimension = c.output_height;
        let remaining: JDimension = total.saturating_sub(c.output_scanline);
        let skip: JDimension = std::cmp::min(num_lines, remaining);
        c.output_scanline = c.output_scanline.saturating_add(skip);
        // Skipping to the bottom is upstream's clamp branch, which runs
        // `finish_input_pass` and sets `eoi_reached` (`jdapistd.c:520-523`)
        // — measured: stock reports `complete 1` after a full-height skip
        // (#468 review probe p3). P4-104.
        if c.output_scanline >= total {
            let priv_ptr: *mut c_void = decompress_private_of(c);
            if let Some(p) = unsafe { priv_from_ptr(priv_ptr) } {
                if !p.body_incomplete {
                    p.eoi_seen = true;
                }
            }
        }
        skip
    })
}

/// `jpeg_crop_scanline(cinfo, *xoffset, *width)`.
///
/// Makes every later `jpeg_read_scanlines` emit only the columns
/// `[xoffset, xoffset + width)` and publishes `width` as `output_width`, as
/// upstream does (`jdapistd.c` `jpeg_crop_scanline`). libjpeg widens the
/// window to the left to an iMCU boundary and reports it through the pointers;
/// this shim does not, so the caller's values stand (P4-103).
///
/// Upstream's guards run first (see [`crop_refusal`]). This entry point used
/// to accept a crop in any state and to clamp a window that left the image:
/// a crop before the start was measured against the previous image's width,
/// and none of them changed `output_width` (P4-353).
///
/// The window is recorded in the private state and applied at row-copy time in
/// `jpeg_read_scanlines`, so the decoded image stays whole.
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `xoffset`, `width` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_crop_scanline(
    cinfo: *mut c_void,
    xoffset: *mut JDimension,
    width: *mut JDimension,
) {
    crate::unwind_guard!(raise cinfo, (), {
        // SAFETY: caller-supplied pointers, read only when neither is NULL.
        // Read before `cinfo` is borrowed, so the read cannot invalidate that
        // borrow if a caller points one of them into its own decompressor.
        let requested: Option<CropRequest> = if xoffset.is_null() || width.is_null() {
            None
        } else {
            Some(unsafe { (*xoffset, *width) })
        };
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        // P4-267: the precision is upstream's first check. The 12/16-bit
        // reads used to ignore this window and copy whole rows, so a caller
        // that sized its rows from the width returned here was overrun.
        if let Err(refusal) = crop_rows(c, priv_state, 8, requested, "jpeg_crop_scanline") {
            record_classic_error(
                &mut priv_state.last_error,
                refusal.context,
                refusal.code,
                refusal.parm,
            )
            .raise(cinfo);
        }
    })
}

/// `jpeg_save_markers(cinfo, marker_code, length_limit)`.
///
/// Records that markers with the given code should be preserved in
/// `Image.saved_markers` when the payload is decoded. A `length_limit`
/// of `0` disables saving for the code (per libjpeg semantics).
///
/// The configuration is consumed by `jpeg_start_decompress` when the
/// body is actually decoded.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_save_markers(
    cinfo: *mut c_void,
    marker_code: c_int,
    length_limit: c_uint,
) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        let code: u8 = (marker_code & 0xFF) as u8;
        if length_limit == 0 {
            priv_state.marker_save.limits.remove(&code);
        } else {
            // Stock libjpeg-turbo's `jpeg_save_markers` (jdmarker.c) raises
            // a non-zero `length_limit` to the minimum needed to identify
            // JFIF APP0 (14 bytes) or Adobe APP14 (12 bytes) — the markers
            // libjpeg's own machinery relies on for colorspace
            // classification. Apply the same floor so a caller that
            // requested e.g. `jpeg_save_markers(cinfo, JPEG_APP0, 1)` sees
            // the canonical 14-byte minimum (matches the C contract; codex
            // review of the marker-list landing flagged the divergence).
            const APP0_DATA_LEN: c_uint = 14;
            const APP14_DATA_LEN: c_uint = 12;
            let effective: c_uint = if code == 0xE0 {
                length_limit.max(APP0_DATA_LEN)
            } else if code == 0xEE {
                length_limit.max(APP14_DATA_LEN)
            } else {
                length_limit
            };
            priv_state.marker_save.limits.insert(code, effective);
        }
    })
}

/// `jpeg_set_marker_processor(cinfo, marker_code, routine)`.
///
/// Installs a custom parser for APPn/COM markers. The routine must
/// follow the libjpeg `boolean (*)(j_decompress_ptr)` prototype and
/// receives `cinfo` so it can read bytes through `cinfo.src`.
///
/// We store the callback pointer in the private state; invocation
/// happens inside `jpeg_start_decompress` via the underlying
/// `Decoder::set_marker_processor` hook, which forwards the marker
/// payload to the caller-supplied routine.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_set_marker_processor(
    cinfo: *mut c_void,
    marker_code: c_int,
    routine: Option<MarkerParserFn>,
) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        let code: u8 = (marker_code & 0xFF) as u8;
        match routine {
            Some(fun) => {
                priv_state.marker_processors.insert(code, fun);
            }
            None => {
                priv_state.marker_processors.remove(&code);
            }
        }
    })
}

/// `jpeg_read_icc_profile(cinfo, **icc_data_ptr, *icc_data_len) -> boolean`.
///
/// Extracts the reassembled ICC profile from the most-recently-decoded
/// image. Returns `TRUE` and populates `*icc_data_ptr`/`*icc_data_len`
/// if a profile is present; returns `FALSE` otherwise.
///
/// The returned buffer is allocated via libc `malloc`; the caller owns
/// it and must release it with `free()` once done, matching upstream
/// libjpeg semantics (see `libjpeg.txt §Special markers`).
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `icc_data_ptr`, `icc_data_len` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_read_icc_profile(
    cinfo: *mut c_void,
    icc_data_ptr: *mut *mut u8,
    icc_data_len: *mut c_uint,
) -> CBoolean {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return 0,
        };
        if icc_data_ptr.is_null() || icc_data_len.is_null() {
            return 0;
        }
        let profile: Option<&[u8]> = priv_state
            .decoded
            .as_ref()
            .and_then(|img| img.icc_profile());
        let profile: &[u8] = match profile {
            Some(p) if !p.is_empty() => p,
            _ => {
                unsafe {
                    *icc_data_ptr = std::ptr::null_mut();
                    *icc_data_len = 0;
                }
                return 0;
            }
        };
        let buf: *mut u8 = libc_from_slice(profile);
        if buf.is_null() {
            unsafe {
                *icc_data_ptr = std::ptr::null_mut();
                *icc_data_len = 0;
            }
            // `jdicc.c:145`. FALSE without it says that there is no profile.
            record_classic_error(
                &mut priv_state.last_error,
                "jpeg_read_icc_profile: out of memory",
                JERR_OUT_OF_MEMORY,
                Some(11),
            )
            .raise(cinfo);
            return 0;
        }
        unsafe {
            *icc_data_ptr = buf;
            *icc_data_len = profile.len() as c_uint;
        }
        1
    })
}

/// The coefficients of the whole image for `jpeg_read_coefficients`, whose
/// NULL without `error_exit` says that the source is suspended. `transupp`
/// does not expect one from a complete file and reads through it.
fn coefficients_of_source(
    priv_state: &mut DecompressPrivate,
) -> Result<libjpeg_turbo_rs::JpegCoefficients, ClassicRaise> {
    const ENTRY_POINT: &str = "jpeg_read_coefficients";
    let bytes: &[u8] = source_of_read(&priv_state.source, &mut priv_state.last_error, ENTRY_POINT)?;
    libjpeg_turbo_rs::read_coefficients(bytes)
        .map_err(|e| record_native_error(&mut priv_state.last_error, ENTRY_POINT, &e))
}

/// `jpeg_read_coefficients(cinfo) -> jvirt_barray_ptr *`.
///
/// Parses the input JPEG entropy-coded data to recover quantized DCT
/// coefficients without performing IDCT or color conversion. Returns
/// a real `jvirt_barray_ptr *` (an array of N component
/// `jvirt_barray_ptr`s allocated through `cinfo->mem`), populated with
/// the parsed coefficients in iMCU-aligned blocks. Each entry is a
/// `JVirtBarrayControl *` realised by `realize_virt_arrays`, so stock
/// `transupp` / `jtransform_*` helpers can iterate it via
/// `cinfo->mem->access_virt_barray` exactly as they would with
/// upstream libjpeg-turbo.
///
/// A read that fails is raised, and NULL says that the source is suspended.
///
/// Storage lifetime is the cinfo's `JPOOL_IMAGE`: the array stays
/// valid until `jpeg_destroy_decompress` (or `jpeg_finish_decompress`
/// + reuse) frees the pool. Callers MUST NOT `free()` the pointer.
///
/// In-process consumers that immediately pass this pointer to
/// `jpeg_write_coefficients(dstinfo, …)` will hit a fast path that
/// recovers the parsed `JpegCoefficients` from the global side table
/// and skips the per-barray re-read; foreign arrays produced by
/// `jtransform_adjust_parameters` (i.e. the destination workspace
/// allocated by transupp) fall through to the slower
/// "materialise from barrays + cinfo metadata" path implemented in
/// `run_coefficient_writer_and_flush`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_read_coefficients(cinfo: *mut c_void) -> *mut c_void {
    crate::unwind_guard!(raise cinfo, std::ptr::null_mut(), {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return std::ptr::null_mut(),
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return std::ptr::null_mut(),
        };

        // `jdtrans.c:51-52`: a lossless frame has no DCT coefficients, and
        // upstream refuses it before touching any state. The shim used to
        // return NULL without `error_exit`, and transupp dereferenced that
        // NULL. Most `jpegtran` transforms of a lossless file crashed there
        // (9 of 14 measured), and since P4-303 published the frame geometry at
        // `jpeg_read_header`, `-perfect` reaches it too instead of stopping
        // at a "not perfect" check that had read zero MCU dimensions.
        if priv_state.is_lossless {
            record_classic_error(
                &mut priv_state.last_error,
                "jpeg_read_coefficients: a lossless frame has no DCT coefficients",
                JERR_NOTIMPL,
                None,
            )
            .raise(cinfo);
            return std::ptr::null_mut();
        }

        // Fast-path: a previous successful `jpeg_read_coefficients` already
        // parsed and registered the array — return the same pointer so
        // repeated polls observe identical handles (matches libjpeg's
        // contract that the returned virt_barray array is stable across
        // reads on the same cinfo).
        if !priv_state.coef_array_ptr.is_null() && priv_state.coefficients.is_some() {
            return priv_state.coef_array_ptr;
        }

        // Upstream's `jdtrans.c:54-58`: entering from READY moves to
        // `DSTATE_RDCOEFS` *before* the absorb loop, so a suspension leaves a
        // state the caller can resume from. Skipping this would strand a
        // transcoder that reached SOS through `jpeg_consume_input`: the
        // coefficient read would complete with the state still READY,
        // `jpeg_input_complete` would report FALSE, and `jpeg_consume_input`
        // would take its READY guard and repeat `REACHED_SOS` forever.
        //
        // Conditioned on READY, as upstream is. Both entry points reach READY
        // since the P4-104 (#468) closure, so a normal transcoder arrives
        // here in it. A caller that arrives from `SCANNING`, or from
        // `INHEADER` (mid-header suspension), keeps the state it had and is
        // let through; upstream refuses both with `JERR_BAD_STATE`
        // (`jdtrans.c:88-93`). That refusal is not ported.
        if c.global_state == DSTATE_READY {
            c.global_state = DSTATE_RDCOEFS;
        }

        // P4-13: if the header was parsed from a through-SOS prefix of a
        // suspending source, finish draining the body to EOI before parsing
        // coefficients (upstream `jpeg_read_coefficients` consumes to EOI). On
        // suspension, return null so the caller refills and retries — from
        // `RDCOEFS`, exactly as upstream's `return NULL` does.
        if priv_state.body_incomplete {
            match finish_body_drain(c, priv_state) {
                Ok(true) => {}
                Ok(false) => return std::ptr::null_mut(),
                Err(failure) => {
                    failure.raise(cinfo);
                    return std::ptr::null_mut();
                }
            }
        }

        let coeffs: libjpeg_turbo_rs::JpegCoefficients = match coefficients_of_source(priv_state) {
            Ok(c) => c,
            Err(failure) => {
                failure.raise(cinfo);
                return std::ptr::null_mut();
            }
        };
        if !coefficients_cover_header(&priv_state.comp_info_storage, &coeffs) {
            drop(coeffs);
            record_classic_error(
                &mut priv_state.last_error,
                "jpeg_read_coefficients: not the file whose header was read",
                JERR_SOI_DUPLICATE,
                None,
            )
            .raise(cinfo);
            return std::ptr::null_mut();
        }

        // Stash the parsed coefficients in a CoefHandle so callers that
        // round-trip through this shim (read_coefficients →
        // write_coefficients on a sibling cinfo) get the cached
        // JpegCoefficients via the side table without rebuilding from
        // individual barray reads.
        priv_state.coefficients = Some(Box::new(CoefHandle {
            magic: CoefHandle::MAGIC,
            inner: coeffs,
        }));
        let handle_ptr: *const CoefHandle =
            priv_state.coefficients.as_deref().expect("just inserted") as *const CoefHandle;

        // Build the foreign-style `jvirt_barray_ptr*` array via cinfo->mem
        // so `transupp` (compiled into stock `jpegtran`) can index it as
        // a plain C array.
        let mem_ptr: *mut c_void = c.mem;
        if mem_ptr.is_null() {
            priv_state.last_error =
                CString::new("jpeg_read_coefficients: cinfo->mem is null").unwrap_or_default();
            return std::ptr::null_mut();
        }
        let mem: &memmgr::JpegMemoryMgr = unsafe { &*(mem_ptr as *const memmgr::JpegMemoryMgr) };
        let alloc_small: memmgr::AllocFn = match mem.alloc_small {
            Some(f) => f,
            None => {
                priv_state.last_error =
                    CString::new("jpeg_read_coefficients: alloc_small not wired")
                        .unwrap_or_default();
                return std::ptr::null_mut();
            }
        };
        let request_virt_barray: memmgr::RequestVirtBarrayFn = match mem.request_virt_barray {
            Some(f) => f,
            None => {
                priv_state.last_error =
                    CString::new("jpeg_read_coefficients: request_virt_barray not wired")
                        .unwrap_or_default();
                return std::ptr::null_mut();
            }
        };
        let realize_virt_arrays: memmgr::RealizeVirtArraysFn = match mem.realize_virt_arrays {
            Some(f) => f,
            None => {
                priv_state.last_error =
                    CString::new("jpeg_read_coefficients: realize_virt_arrays not wired")
                        .unwrap_or_default();
                return std::ptr::null_mut();
            }
        };
        let access_virt_barray: memmgr::AccessVirtBarrayFn = match mem.access_virt_barray {
            Some(f) => f,
            None => {
                priv_state.last_error =
                    CString::new("jpeg_read_coefficients: access_virt_barray not wired")
                        .unwrap_or_default();
                return std::ptr::null_mut();
            }
        };

        let inner: &libjpeg_turbo_rs::JpegCoefficients =
            &priv_state.coefficients.as_deref().expect("set above").inner;
        let n: usize = inner.components.len();
        if n == 0 {
            return std::ptr::null_mut();
        }

        // Allocate the array of `jvirt_barray_ptr` slots from JPOOL_IMAGE.
        // Upstream returns `whole_image[MAX_COMPONENTS]` of a zeroed struct
        // (jdcoefct.h:52, jdcoefct.c:878), so the slots without a component
        // are there, and NULL (P4-365).
        let slots: usize = n.max(MAX_COMPONENTS);
        let array_bytes: usize = slots * std::mem::size_of::<*mut memmgr::JVirtBarrayControl>();
        let array_raw: *mut c_void =
            unsafe { alloc_small(cinfo, memmgr::JPOOL_IMAGE, array_bytes) };
        if array_raw.is_null() {
            priv_state.last_error =
                CString::new("jpeg_read_coefficients: alloc_small returned null")
                    .unwrap_or_default();
            return std::ptr::null_mut();
        }
        let array_slot: *mut *mut memmgr::JVirtBarrayControl =
            array_raw as *mut *mut memmgr::JVirtBarrayControl;
        // SAFETY: `array_slot` points at the `slots` pointers allocated above.
        unsafe { array_slot.write_bytes(0, slots) };

        // Allocate per-component virt barrays. `comp.blocks_x / blocks_y`
        // are already iMCU-padded by the parser (see `read_coefficients`
        // in `src/api/coefficient.rs`), so we can pass them straight
        // through as the requested barray dimensions.
        for (ci, comp) in inner.components.iter().enumerate() {
            let blocks_x: JDimension = comp.blocks_x as JDimension;
            let blocks_y: JDimension = comp.blocks_y as JDimension;
            let v_samp: JDimension = comp.v_sampling as JDimension;
            let barray: *mut memmgr::JVirtBarrayControl = unsafe {
                request_virt_barray(
                    cinfo,
                    memmgr::JPOOL_IMAGE,
                    /*pre_zero=*/ 0,
                    blocks_x,
                    blocks_y,
                    v_samp.max(1),
                )
            };
            if barray.is_null() {
                priv_state.last_error = CString::new(format!(
                    "jpeg_read_coefficients: request_virt_barray(comp={ci}) returned null"
                ))
                .unwrap_or_default();
                return std::ptr::null_mut();
            }
            // SAFETY: `array_slot` points at `slots` pointers, allocated
            // above; `ci < n <= slots`.
            unsafe {
                *array_slot.add(ci) = barray;
            }
        }

        // Realize backing storage for every requested virt array.
        //
        // The shim's `realize_virt_arrays` raises `JERR_NO_BACKING_STORE` /
        // `JERR_OUT_OF_MEMORY` through `error_exit`, and the handler may
        // destroy this decompressor before it leaves (P4-302). No borrow
        // taken above is used past the call: `c`, `priv_state` and the
        // parsed coefficients are re-derived from `cinfo`, and a destroyed
        // object — `jpeg_destroy` nulls `mem`, so the private-state lookup
        // fails — ends the call without touching it.
        unsafe { realize_virt_arrays(cinfo) };
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return std::ptr::null_mut(),
        };
        let priv_state: &mut DecompressPrivate =
            match unsafe { priv_from_ptr(decompress_private_of(c)) } {
                Some(p) => p,
                None => return std::ptr::null_mut(),
            };
        let inner: &libjpeg_turbo_rs::JpegCoefficients = match priv_state.coefficients.as_deref() {
            Some(handle) => &handle.inner,
            None => return std::ptr::null_mut(),
        };

        // Populate each barray with the parsed coefficient blocks, copying
        // through `access_virt_barray` so we use the same access pattern
        // a foreign caller would.
        for (ci, comp) in inner.components.iter().enumerate() {
            let blocks_x_u: usize = comp.blocks_x;
            let blocks_y_u: usize = comp.blocks_y;
            let blocks_x: JDimension = blocks_x_u as JDimension;
            let blocks_y: JDimension = blocks_y_u as JDimension;
            let barray: *mut memmgr::JVirtBarrayControl = unsafe { *array_slot.add(ci) };
            let row_array: memmgr::JBlockArray = unsafe {
                access_virt_barray(cinfo, barray, 0, blocks_y, /*writable=*/ 1)
            };
            if row_array.is_null() {
                priv_state.last_error = CString::new(format!(
                    "jpeg_read_coefficients: access_virt_barray(comp={ci}) returned null"
                ))
                .unwrap_or_default();
                return std::ptr::null_mut();
            }
            for r in 0..blocks_y_u {
                // SAFETY: row_array has `blocks_y` row pointers, each
                // pointing to `blocks_x` JBlocks, allocated by
                // `realize_virt_arrays_impl` through `barray_in_pool`.
                let row_ptr: memmgr::JBlockRow = unsafe { *row_array.add(r) };
                let row_blocks: &mut [memmgr::JBlock] =
                    unsafe { std::slice::from_raw_parts_mut(row_ptr, blocks_x_u) };
                for (c_idx, dst_block) in row_blocks.iter_mut().enumerate() {
                    let blk_idx: usize = r * blocks_x_u + c_idx;
                    // Convert zigzag → natural row-major so foreign
                    // consumers (stock `transupp::do_rot_*` /
                    // `do_transpose / …`) can index coefficients as
                    // `block[i*8+j]` representing the (i,j) DCT element.
                    // Our parser emits zigzag (the order DQT stores), so
                    // we un-zigzag here. `materialize_foreign_coef_arrays`
                    // re-zigzags before re-encoding.
                    let zigzag_block: &[i16; 64] = &comp.blocks[blk_idx];
                    for (natural_pos, slot) in dst_block.iter_mut().enumerate() {
                        let zigzag_pos: usize =
                            libjpeg_turbo_rs::common::quant_table::NATURAL_ORDER[natural_pos];
                        *slot = zigzag_block[zigzag_pos];
                    }
                }
                let _ = blocks_x; // silence unused warning if width is 0.
            }
        }

        // Register the array → CoefHandle mapping so an in-process
        // `jpeg_write_coefficients` can shortcut to the cached
        // JpegCoefficients.
        coef_register_array(array_raw as *const c_void, handle_ptr);
        priv_state.coef_array_ptr = array_raw;

        // The whole datastream is now in the coefficient buffer, which is what
        // upstream's absorb loop ends with: `jdtrans.c` sets `DSTATE_STOPPING`
        // "so that jpeg_finish_decompress does the right thing". Only for a
        // read that entered from READY — see the RDCOEFS note above. The
        // absorb loop also drove the input controller to EOI, so record the
        // flag `jpeg_input_complete` answers from (P4-104, #468).
        if c.global_state == DSTATE_RDCOEFS {
            c.global_state = DSTATE_STOPPING;
            priv_state.eoi_seen = true;
        }

        array_raw
    })
}

/// `jpeg_copy_critical_parameters(srcinfo, dstinfo)`.
///
/// Copies the subset of fields needed by `jpegtran` to re-encode the
/// coefficient arrays returned from `jpeg_read_coefficients`. Mirrors
/// upstream libjpeg-turbo's `jctrans.c::jpeg_copy_critical_parameters`:
/// dimensions, color-space classification, sampling factors, quant
/// tables, JFIF version, density.
///
/// On invalid input (NULL pointers, header-not-yet-parsed, mismatched
/// `is_decompressor` flags) this is a tolerant no-op so callers that
/// chain it before establishing both cinfos cannot crash the process.
///
/// # Safety
///
/// C ABI entry point. `srcinfo`, `dstinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_copy_critical_parameters(srcinfo: *mut c_void, dstinfo: *mut c_void) {
    crate::unwind_guard!(raise dstinfo, (), {
        if srcinfo.is_null() || dstinfo.is_null() {
            return;
        }
        // Snapshot every field we need from src before we borrow dst. The
        // dst borrow path will install a new memory manager pool entry
        // (jpeg_alloc_quant_table) that can outlive the snapshot, so a
        // single read here keeps lifetimes straight.
        let snapshot: SrcCriticalSnapshot = match unsafe { snapshot_src_for_copy(srcinfo) } {
            Some(s) => s,
            None => return,
        };

        let dst: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(dstinfo) } {
            Some(c) => c,
            None => return,
        };
        // Defensive heuristic to keep the existing
        // `*_copy_params_is_noop_safe` smoke test honest: a properly
        // initialised compress cinfo (post `jpeg_CreateCompress`) sets
        // `is_decompressor=0` AND has a non-NULL `mem` (the memory
        // manager installed in CreateCompress). A stack-allocated zeroed
        // dummy buffer fails the `mem` check; bail before
        // `jpeg_set_defaults` writes fields past the buffer's end.
        if dst.is_decompressor != 0 || dst.mem.is_null() {
            return;
        }

        // Step 1: fundamental image dims + input description.
        dst.image_width = snapshot.image_width;
        dst.image_height = snapshot.image_height;
        dst.input_components = snapshot.num_components;
        dst.in_color_space = snapshot.jpeg_color_space;
        // libjpeg 8+: `jpeg_width / jpeg_height` mirror `output_width /
        // output_height` when scaling is in effect; with default 1:1 the
        // output dims equal the image dims.
        dst.jpeg_width = snapshot.image_width;
        dst.jpeg_height = snapshot.image_height;

        // Step 2: install canonical defaults, then override colorspace so
        // the comp_info / quant_tbl_no allocation matches the source.
        unsafe { jpeg_set_defaults(dstinfo) };
        unsafe { jpeg_set_colorspace(dstinfo, snapshot.jpeg_color_space) };

        // Re-borrow because `jpeg_set_*` re-acquired the cinfo through the
        // pointer. The Rust borrow checker cannot see that.
        let dst: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(dstinfo) } {
            Some(c) => c,
            None => return,
        };

        dst.data_precision = snapshot.data_precision;
        dst.CCIR601_sampling = snapshot.ccir601_sampling;

        // Step 3: copy quant tables — allocate slots through
        // `jpeg_alloc_quant_table` so lifetime tracking matches stock
        // libjpeg (the slot lives in the cinfo's permanent pool).
        for tblno in 0..NUM_QUANT_TBLS {
            let src_qt: Option<[u16; DCTSIZE2]> = snapshot.quant_tables[tblno];
            let Some(src_quantval) = src_qt else { continue };
            let mut slot: *mut JQuantTblPublic = dst.quant_tbl_ptrs[tblno];
            if slot.is_null() {
                slot = unsafe { jpeg_alloc_quant_table(dstinfo) };
                if slot.is_null() {
                    return;
                }
                // Re-borrow once more to install the slot.
                let dst2: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(dstinfo) } {
                    Some(c) => c,
                    None => return,
                };
                dst2.quant_tbl_ptrs[tblno] = slot;
            }
            // SAFETY: `slot` was either allocated by us above or was already
            // installed by `jpeg_set_defaults`. Either way, it points at a
            // live `JQuantTblPublic` aligned for direct field writes.
            unsafe {
                (*slot).quantval = src_quantval;
                (*slot).sent_table = 0;
            }
        }

        // Step 4: copy num_components and per-component info. Re-borrow
        // because the quant-table install used a fresh borrow.
        let dst: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(dstinfo) } {
            Some(c) => c,
            None => return,
        };
        let n: usize = snapshot.components.len();
        if n == 0 {
            // The snapshot read no component, because there are too many.
            invoke_error_exit_parm2(
                dstinfo,
                JERR_COMPONENT_COUNT,
                snapshot.num_components,
                MAX_COMPONENTS as c_int,
            );
            return;
        }
        dst.num_components = snapshot.num_components;
        if !dst.comp_info.is_null() {
            // SAFETY: `n <= MAX_COMPONENTS`, and `jpeg_set_defaults` has just
            // allocated that many, unless the application brought its own
            // array for the components of this image.
            let dst_comps: &mut [JpegComponentInfoPublic] =
                unsafe { std::slice::from_raw_parts_mut(dst.comp_info, n) };
            for (ci, dst_comp) in dst_comps.iter_mut().enumerate().take(n) {
                let src_comp: &SrcComponentSnapshot = &snapshot.components[ci];
                dst_comp.component_id = src_comp.component_id;
                dst_comp.component_index = ci as c_int;
                dst_comp.h_samp_factor = src_comp.h_samp_factor;
                dst_comp.v_samp_factor = src_comp.v_samp_factor;
                dst_comp.quant_tbl_no = src_comp.quant_tbl_no;
                // Re-link the per-component quant_table pointer at the
                // newly-installed dst slot so downstream `jpeg_finish_compress`
                // (and any tooling that walks comp_info[i].quant_table) sees
                // the dst-side table, not a stray src pointer.
                let qno: usize = src_comp.quant_tbl_no.max(0) as usize;
                if qno < NUM_QUANT_TBLS {
                    dst_comp.quant_table = dst.quant_tbl_ptrs[qno];
                }
            }
        }

        // Step 5: JFIF version + density. Mirror upstream's "only copy on
        // saw_JFIF_marker, and not for major-version > 1" guard.
        if snapshot.saw_jfif_marker != 0 {
            if snapshot.jfif_major_version == 1 {
                dst.JFIF_major_version = snapshot.jfif_major_version;
                dst.JFIF_minor_version = snapshot.jfif_minor_version;
            }
            dst.density_unit = snapshot.density_unit;
            dst.X_density = snapshot.x_density;
            dst.Y_density = snapshot.y_density;
        }
    })
}

/// Per-component subset of the source snapshot used by
/// `jpeg_copy_critical_parameters`.
struct SrcComponentSnapshot {
    component_id: c_int,
    h_samp_factor: c_int,
    v_samp_factor: c_int,
    quant_tbl_no: c_int,
}

/// Snapshot of every src field `jpeg_copy_critical_parameters` reads,
/// so we can release the src borrow before we start mutating dst.
struct SrcCriticalSnapshot {
    image_width: JDimension,
    image_height: JDimension,
    num_components: c_int,
    jpeg_color_space: c_int,
    data_precision: c_int,
    ccir601_sampling: CBoolean,
    saw_jfif_marker: CBoolean,
    jfif_major_version: u8,
    jfif_minor_version: u8,
    density_unit: u8,
    x_density: u16,
    y_density: u16,
    quant_tables: [Option<[u16; DCTSIZE2]>; NUM_QUANT_TBLS],
    /// Empty if `num_components` is over [`MAX_COMPONENTS`].
    components: Vec<SrcComponentSnapshot>,
}

/// Read every field `jpeg_copy_critical_parameters` needs from the
/// source decompress cinfo into a self-owned struct. Returns `None`
/// for invalid input so the caller can no-op.
///
/// # Safety
/// `srcinfo` must be a valid `*mut JpegDecompressPublic` whose header
/// has been parsed (i.e. `num_components > 0`, `comp_info` non-NULL).
unsafe fn snapshot_src_for_copy(srcinfo: *mut c_void) -> Option<SrcCriticalSnapshot> {
    let src: &mut JpegDecompressPublic = unsafe { cinfo_mut(srcinfo) }?;
    if src.num_components <= 0 {
        return None;
    }
    let n: usize = src.num_components as usize;
    if src.comp_info.is_null() {
        return None;
    }
    // `num_components` is the application's to change. Upstream refuses a count
    // over the array's size before it reads a component (jctrans.c:118-120).
    let src_comps: &[JpegComponentInfoPublic] = if n > MAX_COMPONENTS {
        &[]
    } else {
        // SAFETY: `jpeg_read_header` allocated `num_components` entries.
        unsafe { std::slice::from_raw_parts(src.comp_info, n) }
    };
    let components: Vec<SrcComponentSnapshot> = src_comps
        .iter()
        .map(|c| SrcComponentSnapshot {
            component_id: c.component_id,
            h_samp_factor: c.h_samp_factor,
            v_samp_factor: c.v_samp_factor,
            quant_tbl_no: c.quant_tbl_no,
        })
        .collect();

    let mut quant_tables: [Option<[u16; DCTSIZE2]>; NUM_QUANT_TBLS] = Default::default();
    for (i, slot) in src.quant_tbl_ptrs.iter().enumerate() {
        if !slot.is_null() {
            // SAFETY: caller (header-parsed cinfo) ensures the slot
            // contains a live `JQuantTblPublic`.
            let qt: &JQuantTblPublic = unsafe { &**slot };
            quant_tables[i] = Some(qt.quantval);
        }
    }
    // Fallback: our `jpeg_read_header` does not yet populate the
    // public `quant_tbl_ptrs` slots (the parser keeps tables internally
    // until `read_coefficients` runs). When a caller has already called
    // `jpeg_read_coefficients`, the parsed `JpegCoefficients.quant_tables`
    // hold the values in natural order, as `quantval` does — pull from
    // there so jpegtran-style sequences
    // (`read_header → read_coefficients → copy_critical_parameters`)
    // see non-zero quant tables on the dst cinfo.
    let priv_ptr: *mut c_void = decompress_private_of(src);
    if let Some(p) = unsafe { priv_from_ptr(priv_ptr) } {
        if let Some(handle) = p.coefficients.as_deref() {
            for (tblno, table) in handle.inner.quant_tables.iter().enumerate() {
                if tblno < NUM_QUANT_TBLS && quant_tables[tblno].is_none() {
                    quant_tables[tblno] = Some(*table);
                }
            }
        }
    }

    Some(SrcCriticalSnapshot {
        image_width: src.image_width,
        image_height: src.image_height,
        num_components: src.num_components,
        jpeg_color_space: src.jpeg_color_space,
        data_precision: src.data_precision,
        ccir601_sampling: src.CCIR601_sampling,
        saw_jfif_marker: src.saw_JFIF_marker,
        jfif_major_version: src.JFIF_major_version,
        jfif_minor_version: src.JFIF_minor_version,
        density_unit: src.density_unit,
        x_density: src.X_density,
        y_density: src.Y_density,
        quant_tables,
        components,
    })
}

/// `jpeg_core_output_dimensions(cinfo)`.
///
/// The first part of [`jpeg_calc_output_dimensions`], which upstream exports
/// for transcoders: `jtransform_request_workspace` sizes the workspace of
/// `jpegtran -rotate / -transpose / …` from it. It publishes `output_width` and
/// `output_height` in any state and, like upstream's (`jdmaster.c`), leaves the
/// output components alone. The `min_DCT_*_scaled_size` that transupp reads
/// through its `_min_DCT_*` accessors are `jpeg_read_header`'s here
/// (`publish_initial_setup`, P4-303); upstream's follow the scale (P4-307).
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_core_output_dimensions(cinfo: *mut c_void) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        // SAFETY: `master` is the private state `jpeg_CreateDecompress`
        // installed (or NULL, which yields `None`); the borrow of it, a
        // separate allocation from `cinfo`, ends with this expression.
        let lossless: bool =
            unsafe { priv_from_ptr(decompress_private_of(c)) }.is_some_and(|p| p.is_lossless);
        core_output_dimensions(c, lossless);
    })
}

// ---------------------------------------------------------------------------
// 12-bit / 16-bit scanline entry points (FFI C1-3).
//
// These mirror the main `jpeg_read_scanlines` flow but speak 16-bit
// storage types (i16 for 12-bit samples, u16 for 16-bit samples). The
// underlying Rust decode path handles both by delegating to
// `decompress_12bit` / `decompress_16bit`.
// ---------------------------------------------------------------------------

/// 12-bit decode state hung off the private struct when
/// `jpeg12_read_scanlines` is active. Populated lazily on first call.
#[derive(Default)]
struct Decoded12 {
    data: Vec<i16>,
    width: usize,
    height: usize,
    num_components: usize,
    /// Row cursor for scanline reads; independent of the 8-bit cursor so
    /// clients can mix-and-match in principle (though real consumers
    /// pick one precision per decode).
    cursor: JDimension,
}

/// 16-bit decode state. Same shape as `Decoded12` but with `u16` samples.
#[derive(Default)]
struct Decoded16 {
    data: Vec<u16>,
    width: usize,
    height: usize,
    num_components: usize,
    cursor: JDimension,
}

/// The 12-/16-bit decoded state, one slot per `DecompressPrivate`
/// (`DecompressPrivate::high_precision`). Populated lazily by the first
/// `jpeg12_read_scanlines` / `jpeg16_read_scanlines` call.
#[derive(Default)]
struct HighPrecisionSlot {
    dec12: Option<Decoded12>,
    dec16: Option<Decoded16>,
}

/// A horizontal crop: `width` pixels from column `x`.
#[derive(Clone, Copy)]
struct CropWindow {
    x: usize,
    width: usize,
}

/// The bytes that a read decodes, or the failure to raise when there are none.
fn source_of_read<'a>(
    source: &'a JpegSource,
    last_error: &mut CString,
    entry_point: &'static str,
) -> Result<&'a [u8], ClassicRaise> {
    source
        .as_bytes()
        .ok_or_else(|| record_classic_error(last_error, entry_point, JERR_NO_IMAGE, None))
}

/// Decode the image for `jpeg12_read_scanlines`, unless an earlier read did.
/// `Ok(false)` says that the source has not delivered the whole image yet
/// (P4-13).
///
/// Every other failure is returned, and the entry point raises it. A read that
/// returns 0 without `error_exit` says that the source is suspended, and
/// `djpeg` would read again without end (P4-300).
fn hp_take_or_init_12(priv_state: &mut DecompressPrivate) -> Result<bool, ClassicRaise> {
    const ENTRY_POINT: &str = "jpeg12_read_scanlines";
    if priv_state.high_precision.dec12.is_some() {
        return Ok(true);
    }
    if priv_state.body_incomplete {
        return Ok(false);
    }
    let bytes: &[u8] = source_of_read(&priv_state.source, &mut priv_state.last_error, ENTRY_POINT)?;
    let img: libjpeg_turbo_rs::precision::Image12 =
        libjpeg_turbo_rs::precision::decompress_12bit(bytes)
            .map_err(|e| record_native_error(&mut priv_state.last_error, ENTRY_POINT, &e))?;
    priv_state.high_precision.dec12 = Some(Decoded12 {
        data: img.data,
        width: img.width,
        height: img.height,
        num_components: img.num_components,
        cursor: 0,
    });
    Ok(true)
}

/// As [`hp_take_or_init_12`], for `jpeg16_read_scanlines`.
fn hp_take_or_init_16(priv_state: &mut DecompressPrivate) -> Result<bool, ClassicRaise> {
    const ENTRY_POINT: &str = "jpeg16_read_scanlines";
    if priv_state.high_precision.dec16.is_some() {
        return Ok(true);
    }
    if priv_state.body_incomplete {
        return Ok(false);
    }
    let bytes: &[u8] = source_of_read(&priv_state.source, &mut priv_state.last_error, ENTRY_POINT)?;
    let img: libjpeg_turbo_rs::precision::Image16 =
        libjpeg_turbo_rs::precision::decompress_16bit(bytes)
            .map_err(|e| record_native_error(&mut priv_state.last_error, ENTRY_POINT, &e))?;
    priv_state.high_precision.dec16 = Some(Decoded16 {
        data: img.data,
        width: img.width,
        height: img.height,
        num_components: img.num_components,
        cursor: 0,
    });
    Ok(true)
}

/// `jpeg12_read_scanlines(cinfo, scanlines, max_lines) -> JDIMENSION`.
///
/// 12-bit variant: emits `i16` samples rather than `u8`. Each row pointer in
/// `scanlines` must point at `output_width * output_components` samples — the
/// row `jpeg_start_decompress` publishes, narrowed by `jpeg12_crop_scanline`.
///
/// The decode delivers only the frame's default output colour space at full
/// size; `jpeg_start_decompress` refuses a request for another row
/// (another `out_color_space`, `quantize_colors`, IDCT scaling), and
/// honouring it is P4-98. As upstream does, data of another precision is
/// refused with `JERR_BAD_PRECISION` and a read before a successful start with
/// `JERR_BAD_STATE`, and no read copies more than the published row: a decode
/// wider than it is refused with `JERR_BUFFER_SIZE` before any row is written
/// (P4-267). A decode that fails is raised, and 0 says that the source is
/// suspended. A 9-12-bit lossless frame, and a 12-bit frame that is
/// progressive, arithmetic-coded or in several scans, starts but is not decoded
/// here yet, so its first read raises (P4-300).
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `scanlines` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg12_read_scanlines(
    cinfo: *mut c_void,
    scanlines: *mut *mut i16,
    max_lines: JDimension,
) -> JDimension {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return 0,
        };
        if let Some(refusal) = scanline_read_refusal(c, priv_state, 12, "jpeg12_read_scanlines") {
            record_classic_error(
                &mut priv_state.last_error,
                refusal.context,
                refusal.code,
                refusal.parm,
            )
            .raise(cinfo);
            return 0;
        }
        if scanlines.is_null() || max_lines == 0 {
            return 0;
        }
        match hp_take_or_init_12(priv_state) {
            Ok(true) => {}
            Ok(false) => return 0,
            Err(failure) => {
                failure.raise(cinfo);
                return 0;
            }
        }
        let crop: Option<CropWindow> = priv_state.crop;
        let dec: &mut Decoded12 = priv_state
            .high_precision
            .dec12
            .as_mut()
            .expect("decoded above");
        let window: CropWindow = crop_columns(crop, dec.width);
        if let Some(refusal) = published_row_refusal(
            c,
            window.width * dec.num_components,
            "jpeg12_read_scanlines",
        ) {
            record_classic_error(
                &mut priv_state.last_error,
                refusal.context,
                refusal.code,
                refusal.parm,
            )
            .raise(cinfo);
            return 0;
        }
        let produced: JDimension = read_scanlines_12_inner(dec, window, scanlines, max_lines);
        // Mirror jdapistd.c: the public scanline counter drives wrppm's main
        // loop (`while output_scanline < output_height`). Not advancing it
        // here causes the caller to spin forever.
        c.output_scanline = c.output_scanline.saturating_add(produced);
        produced
    })
}

/// P4-267: the guards upstream's `jpeg_read_scanlines` raises before it reads
/// (`jdapistd.c`), in its order, for the `bits`-sample read entry point.
///
/// First the precision: lossy data must be exactly `bits`; lossless data may
/// be narrower (2-8 for the 8-bit reads, 9-12 for the 12-bit ones, 13-16 for
/// the 16-bit ones). Then the state: upstream reads only in
/// `DSTATE_SCANNING`, the state a *successful* `jpeg_start_decompress` leaves.
/// Before it, the published row is not this request's: a refused start
/// publishes the refused request's row and leaves the state alone, and a
/// reused handle still publishes the previous image's row after the next
/// header. The 8-bit reads had neither check until P4-353.
///
/// A start that accepted raw data leaves `DSTATE_RAW_OK` upstream. It has
/// published no row either, so it counts as that state here, whatever
/// `global_state` says.
fn scanline_read_refusal(
    c: &JpegDecompressPublic,
    priv_state: &DecompressPrivate,
    bits: c_int,
    entry_point: &'static str,
) -> Option<RowRefusal> {
    let narrowest: c_int = match (priv_state.is_lossless, bits) {
        (false, _) => bits,
        (true, 8) => 2,
        (true, _) => bits - 3,
    };
    if !(narrowest..=bits).contains(&c.data_precision) {
        return Some(RowRefusal {
            code: JERR_BAD_PRECISION,
            parm: Some(c.data_precision),
            context: entry_point,
        });
    }
    let state: c_int = match c.global_state {
        DSTATE_SCANNING if priv_state.raw_accepted => DSTATE_RAW_OK,
        state => state,
    };
    (state != DSTATE_SCANNING).then_some(RowRefusal {
        code: JERR_BAD_STATE,
        parm: Some(state),
        context: entry_point,
    })
}

/// P4-267: `Some` when a row of `copied_samples` would not fit the row the
/// caller sized from the published `output_width × output_components`.
///
/// `jpeg_start_decompress` publishes exactly the decode's row, and
/// `jpeg12_crop_scanline` narrows both together, so this holds the copy to the
/// published fields whatever changed them since: `jpeg_core_output_dimensions`
/// called again after start with another request, or a source replaced under a
/// started decompressor.
fn published_row_refusal(
    c: &JpegDecompressPublic,
    copied_samples: usize,
    entry_point: &'static str,
) -> Option<RowRefusal> {
    let published_samples: usize = c.output_width as usize * c.output_components.max(0) as usize;
    (copied_samples > published_samples).then_some(RowRefusal {
        code: JERR_BUFFER_SIZE,
        parm: None,
        context: entry_point,
    })
}

/// The columns a read copies: the crop window, clamped to the decode it
/// applies to (it may have been recorded against the published width, before
/// there was a decode to measure), or the whole row.
fn crop_columns(crop: Option<CropWindow>, decoded_width: usize) -> CropWindow {
    match crop {
        Some(window) => {
            let x: usize = window.x.min(decoded_width);
            CropWindow {
                x,
                width: window.width.min(decoded_width - x),
            }
        }
        None => CropWindow {
            x: 0,
            width: decoded_width,
        },
    }
}

fn read_scanlines_12_inner(
    dec: &mut Decoded12,
    window: CropWindow,
    scanlines: *mut *mut i16,
    max_lines: JDimension,
) -> JDimension {
    let row_samples: usize = dec.width * dec.num_components;
    let total: JDimension = dec.height as JDimension;
    let remaining: JDimension = total.saturating_sub(dec.cursor);
    let to_copy: JDimension = std::cmp::min(max_lines, remaining);
    if to_copy == 0 {
        return 0;
    }
    for i in 0..(to_copy as usize) {
        // SAFETY: caller-provided row-pointer array.
        let dst: *mut i16 = unsafe { *scanlines.add(i) };
        if dst.is_null() {
            break;
        }
        let row: usize = dec.cursor as usize + i;
        let src_off: usize = row * row_samples + window.x * dec.num_components;
        let src_len: usize = window.width * dec.num_components;
        let src: &[i16] = &dec.data[src_off..src_off + src_len];
        // SAFETY: `src_len` is at most the published
        // `output_width × output_components` (checked by the caller), which is
        // what the caller sized each row to hold.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src_len);
        }
    }
    dec.cursor += to_copy;
    to_copy
}

/// `jpeg12_skip_scanlines(cinfo, num_lines) -> JDIMENSION`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg12_skip_scanlines(
    cinfo: *mut c_void,
    num_lines: JDimension,
) -> JDimension {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let dec: &mut Decoded12 = match unsafe { priv_from_ptr(priv_ptr) }
            .and_then(|p| p.high_precision.dec12.as_mut())
        {
            Some(d) => d,
            None => return 0,
        };
        let total: JDimension = dec.height as JDimension;
        let remaining: JDimension = total.saturating_sub(dec.cursor);
        let skipped: JDimension = std::cmp::min(num_lines, remaining);
        dec.cursor += skipped;
        c.output_scanline = c.output_scanline.saturating_add(skipped);
        skipped
    })
}

/// `jpeg12_crop_scanline(cinfo, *xoffset, *width)`.
///
/// Records the window `[xoffset, xoffset + width)` for every later 12-bit
/// read and publishes its width as `output_width`, as upstream does
/// (`jdapistd.c` `jpeg_crop_scanline`). Unlike upstream, the offset is not
/// widened to an iMCU boundary, so the caller's values stand (P4-98).
///
/// Upstream's guards run first, in its order (see [`crop_refusal`]): the
/// crop is allowed only between `jpeg_start_decompress` and the first read,
/// on 12-bit lossy scanline output, for a window inside the current
/// `output_width`. A request for the whole current width changes nothing.
/// The window used to live in the decoded state, so a crop made before the
/// first read was dropped and the reads wrote whole rows into rows sized from
/// the returned width; a crop before start published a width the start then
/// replaced (P4-267).
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `xoffset`, `width` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg12_crop_scanline(
    cinfo: *mut c_void,
    xoffset: *mut JDimension,
    width: *mut JDimension,
) {
    crate::unwind_guard!(raise cinfo, (), {
        // SAFETY: caller-supplied pointers, read only when neither is NULL.
        // Read before `cinfo` is borrowed, so the read cannot invalidate that
        // borrow if a caller points one of them into its own decompressor.
        let requested: Option<CropRequest> = if xoffset.is_null() || width.is_null() {
            None
        } else {
            Some(unsafe { (*xoffset, *width) })
        };
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        if let Err(refusal) = crop_rows(c, priv_state, 12, requested, "jpeg12_crop_scanline") {
            record_classic_error(
                &mut priv_state.last_error,
                refusal.context,
                refusal.code,
                refusal.parm,
            )
            .raise(cinfo);
        }
    })
}

/// A crop request as the caller passes it: `(xoffset, width)`.
type CropRequest = (JDimension, JDimension);

/// Record the caller's crop for the `bits`-sample rows and publish its width,
/// or return the refusal for the entry point to raise.
fn crop_rows(
    c: &mut JpegDecompressPublic,
    priv_state: &mut DecompressPrivate,
    bits: c_int,
    requested: Option<CropRequest>,
    entry_point: &'static str,
) -> Result<(), RowRefusal> {
    let (x, w): CropRequest =
        crop_refusal(c, priv_state.is_lossless, bits, requested, entry_point)?;
    // "No need to do anything if the caller wants the entire width."
    if w == c.output_width {
        return Ok(());
    }
    priv_state.crop = Some(CropWindow {
        x: x as usize,
        width: w as usize,
    });
    c.output_width = w;
    Ok(())
}

/// Upstream's `jpeg_crop_scanline` guards (`jdapistd.c`), in its order:
/// the precision (`JERR_BAD_PRECISION`; the entry point crops `bits`-sample
/// rows only, and there is none for 16), lossless or raw-data output
/// (`JERR_NOTIMPL`), the state — only after a successful start and before the
/// first read (`JERR_BAD_STATE`) — the out-parameters (`JERR_BAD_CROP_SPEC`),
/// and a window inside the current `output_width` (`JERR_WIDTH_OVERFLOW`).
/// Upstream checks a later crop against the width the previous one published,
/// and so does this.
fn crop_refusal(
    c: &JpegDecompressPublic,
    lossless: bool,
    bits: c_int,
    requested: Option<CropRequest>,
    entry_point: &'static str,
) -> Result<CropRequest, RowRefusal> {
    let refusal = |code: c_int, parm: Option<c_int>| RowRefusal {
        code,
        parm,
        context: entry_point,
    };
    if c.data_precision != bits {
        return Err(refusal(JERR_BAD_PRECISION, Some(c.data_precision)));
    }
    if lossless || c.raw_data_out != 0 {
        return Err(refusal(JERR_NOTIMPL, None));
    }
    let started: bool = c.global_state == DSTATE_SCANNING || c.global_state == DSTATE_BUFIMAGE;
    if !started || c.output_scanline != 0 {
        return Err(refusal(JERR_BAD_STATE, Some(c.global_state)));
    }
    let Some((x, w)) = requested else {
        return Err(refusal(JERR_BAD_CROP_SPEC, None));
    };
    if w == 0 || u64::from(x) + u64::from(w) > u64::from(c.output_width) {
        return Err(refusal(JERR_WIDTH_OVERFLOW, None));
    }
    Ok((x, w))
}

/// `jpeg16_read_scanlines(cinfo, scanlines, max_lines) -> JDIMENSION`.
///
/// 16-bit variant (lossless-only per SOF3). Emits `u16` samples into rows of
/// `output_width * output_components`, with the same refusals as
/// `jpeg12_read_scanlines` (P4-267). For lossless frames, upstream's own
/// refusals of grayscale output from colour and of quantization above 12
/// bits are matched, and the output is never scaled, as upstream. A colour
/// space other than the frame's own, as upstream classifies it, is refused
/// and the frame's own is served (see `high_precision_decode_delivers`),
/// except `JCS_RGB` or `JCS_EXT_RGB` from a YCbCr-coded frame and `JCS_CMYK`
/// from a YCCK-coded one, which return the stored samples where upstream
/// refuses them (P4-64); the RGB layouts other than `JCS_RGB`/`JCS_EXT_RGB`,
/// which upstream reorders into, are refused (P4-98). A 13-15-bit lossless
/// frame starts but is not decoded here yet, so its first read raises
/// (P4-300).
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `scanlines` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg16_read_scanlines(
    cinfo: *mut c_void,
    scanlines: *mut *mut u16,
    max_lines: JDimension,
) -> JDimension {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return 0,
        };
        if let Some(refusal) = scanline_read_refusal(c, priv_state, 16, "jpeg16_read_scanlines") {
            record_classic_error(
                &mut priv_state.last_error,
                refusal.context,
                refusal.code,
                refusal.parm,
            )
            .raise(cinfo);
            return 0;
        }
        if scanlines.is_null() || max_lines == 0 {
            return 0;
        }
        match hp_take_or_init_16(priv_state) {
            Ok(true) => {}
            Ok(false) => return 0,
            Err(failure) => {
                failure.raise(cinfo);
                return 0;
            }
        }
        let dec: &mut Decoded16 = priv_state
            .high_precision
            .dec16
            .as_mut()
            .expect("decoded above");
        let row_samples: usize = dec.width * dec.num_components;
        if let Some(refusal) = published_row_refusal(c, row_samples, "jpeg16_read_scanlines") {
            record_classic_error(
                &mut priv_state.last_error,
                refusal.context,
                refusal.code,
                refusal.parm,
            )
            .raise(cinfo);
            return 0;
        }
        let produced: JDimension = {
            let total: JDimension = dec.height as JDimension;
            let remaining: JDimension = total.saturating_sub(dec.cursor);
            let to_copy: JDimension = std::cmp::min(max_lines, remaining);
            if to_copy == 0 {
                return 0;
            }
            for i in 0..(to_copy as usize) {
                let dst: *mut u16 = unsafe { *scanlines.add(i) };
                if dst.is_null() {
                    break;
                }
                let row: usize = dec.cursor as usize + i;
                let src_off: usize = row * row_samples;
                let src: &[u16] = &dec.data[src_off..src_off + row_samples];
                // SAFETY: `row_samples` fits the published row (checked above),
                // which is what the caller sized each row to hold.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), dst, row_samples);
                }
            }
            dec.cursor += to_copy;
            to_copy
        };
        c.output_scanline = c.output_scanline.saturating_add(produced);
        produced
    })
}

// ---------------------------------------------------------------------------
// Raw-data decode entry points.
//
// Stock libjpeg's `jpeg_read_raw_data` delivers one iMCU row of
// pre-downsampled component planes per call, bypassing colour
// conversion and chroma upsampling.  The caller allocates a JSAMPIMAGE
// (pointer-to-pointer-to-pointer) with one entry per component; each
// component entry is an array of `v_samp_factor * DCTSIZE` row pointers,
// and each row holds `width_in_blocks * DCTSIZE` samples — what
// `libjpeg.txt:2976-2981` tells the caller to allocate (see
// `raw_copy_extents`).
//
// Upstream contract (jdapistd.c `_jpeg_read_raw_data`):
//   - Returns `max_v_samp_factor * DCTSIZE` rows on success.
//   - Returns 0 with `JWRN_TOO_MUCH_DATA` if output_scanline >=
//     output_height (caller has already consumed all data).
//   - Errors: JERR_BUFFER_SIZE if max_lines is too small.
//
// Implementation — lazy materialisation:
//   On the first call, `decompress_raw` (`decompress_raw_12` for
//   `jpeg12_read_raw_data`) is invoked once on the stored source bytes and
//   the result is cached. Each call copies the next iMCU row of the cached
//   planes into the caller's row-pointer array and advances
//   `output_scanline`.
//
// Scope limitations:
//   - 8-bit baseline/progressive through `jpeg_read_raw_data`, 12-bit
//     through `jpeg12_read_raw_data`; each refuses the other precision.
//   - Lossless (SOF3/SOF11) is not implemented; those streams do not
//     use iMCU rows in the DCT sense. Bail out with an error.
// ---------------------------------------------------------------------------

const DCTSIZE: usize = 8;

/// Per component, the `(samples, rows)` of the cached plane that the raw-data
/// reads may copy: `width_in_blocks * DCTSIZE` by `height_in_blocks *
/// DCTSIZE`, the buffer `libjpeg.txt:2976-2981` tells the caller to allocate.
/// Entirely dummy blocks past it "are not processed so you need not allocate
/// space for them", and upstream writes none of them: `jdcoefct.c` bounds the
/// columns by `last_MCU_col[ci]` (`:350`, from `width_in_blocks`,
/// `jdinput.c:129`) and the last iMCU row's block rows by `height_in_blocks`
/// (`:339-340`); the single-pass path's `useful_width` / `last_row_height`
/// (`:150-158`) stop at the same blocks. P4-195 (#615): the copy used the
/// MCU-aligned plane extent and wrote 112 samples into each 104-sample Y row
/// of the manual's own 101x101 4:2:0 example, and the eight dummy Y rows
/// below it.
///
/// `jdinput.c:119-124` computes `width_in_blocks` as
/// `jdiv_round_up(image_width * h_samp_factor, max_h_samp_factor * DCTSIZE)`.
/// The cached planes are MCU-aligned (`MCUs * samp_factor * DCTSIZE`,
/// `RawImage::plane_widths`), so a plane's share of the widest plane is
/// exactly `samp_factor / max_samp_factor`. Taking the ratio from the planes
/// the copy reads, rather than from the caller-writable `comp_info`, keeps the
/// bound tied to the source and leaves no case without one. The `min` is
/// defensive: the block extent never exceeds the MCU extent.
fn raw_copy_extents(
    image_width: usize,
    image_height: usize,
    plane_widths: &[usize],
    plane_heights: &[usize],
) -> Vec<(usize, usize)> {
    let block_extent = |image_extent: usize, plane_extent: usize, widest: usize| -> usize {
        if widest == 0 {
            return 0;
        }
        let blocks: u64 =
            (image_extent as u64 * plane_extent as u64).div_ceil(widest as u64 * DCTSIZE as u64);
        (blocks * DCTSIZE as u64).min(plane_extent as u64) as usize
    };
    let widest: usize = plane_widths.iter().copied().max().unwrap_or(0);
    let tallest: usize = plane_heights.iter().copied().max().unwrap_or(0);
    plane_widths
        .iter()
        .zip(plane_heights)
        .map(|(&plane_width, &plane_height)| {
            (
                block_extent(image_width, plane_width, widest),
                block_extent(image_height, plane_height, tallest),
            )
        })
        .collect()
}

/// True when the coefficient arrays hold at least the blocks that the header
/// gave each component. The arrays carry no size of their own: the application
/// indexes them by `comp_info`, and may write to them.
///
/// They do, unless the source was replaced after the header was read. Upstream
/// then reads the new bytes as the rest of the old file, meets their SOI marker
/// and raises `JERR_SOI_DUPLICATE`; here they are read as the file they are,
/// and the arrays of a smaller one were handed out (P4-353). Without a header
/// there is no `comp_info` to index by; that call is P4-163.
fn coefficients_cover_header(
    header: &[JpegComponentInfoPublic],
    read: &libjpeg_turbo_rs::JpegCoefficients,
) -> bool {
    header.is_empty()
        || header.len() == read.components.len()
            && header.iter().zip(&read.components).all(|(named, array)| {
                named.width_in_blocks as usize <= array.blocks_x
                    && named.height_in_blocks as usize <= array.blocks_y
            })
}

/// `Some` when a raw-data read has no planes to give (P4-353). As upstream
/// (`jdapistd.c` `_jpeg_read_raw_data`), after the precision, which each read
/// checks itself:
///
/// - A lossless frame has no DCT blocks. The start switches its raw-data
///   output off, but an application can switch it on again while the start
///   waits for input, or during a buffered-image output.
/// - No raw-data output is running. Only `DSTATE_RAW_OK` passes, so a refused
///   start, whose request the planes would not match, leaves nothing to read.
///   A buffered-image start whose body is still draining publishes
///   `DSTATE_SCANNING` whatever `raw_data_out` says (P4-13), so that counts
///   too.
///
/// And beyond upstream, whose planes are scaled: the start accepted rows at
/// another scale, and the planes are the unscaled ones (P4-307).
fn raw_read_refusal(
    c: &JpegDecompressPublic,
    priv_state: &DecompressPrivate,
    entry_point: &'static str,
) -> Option<RowRefusal> {
    if priv_state.is_lossless {
        return Some(RowRefusal {
            code: JERR_NOTIMPL,
            parm: None,
            context: "raw-data read: a lossless frame has no DCT blocks",
        });
    }
    let deferred: bool =
        c.global_state == DSTATE_SCANNING && c.buffered_image != 0 && c.raw_data_out != 0;
    if c.global_state != DSTATE_RAW_OK && !deferred {
        return Some(RowRefusal {
            code: JERR_BAD_STATE,
            parm: Some(c.global_state),
            context: entry_point,
        });
    }
    let scaled: bool = priv_state
        .row_request
        .is_some_and(|request: RowRequest| request.scale.block_size() != DCTSIZE);
    scaled.then_some(RowRefusal {
        code: JERR_NOTIMPL,
        parm: None,
        context: "raw-data read: raw-data output is not scaled (P4-307)",
    })
}

/// `Some` when a plane holds more than the header said. The caller sized its
/// rows from `comp_info`, `width_in_blocks * DCTSIZE` samples in each of
/// `height_in_blocks * DCTSIZE` rows, and `extents` are the `(samples, rows)`
/// about to be copied ([`raw_copy_extents`]).
///
/// The two are the same, unless the source was replaced after the header was
/// read. Upstream then decodes the new bytes into the old geometry; here they
/// are decoded as the image they are, and a larger one was copied past the
/// caller's rows (P4-353).
fn raw_extent_refusal(
    comp_info: &[JpegComponentInfoPublic],
    extents: &[(usize, usize)],
    entry_point: &'static str,
) -> Option<RowRefusal> {
    let fits: bool = comp_info.len() == extents.len()
        && comp_info
            .iter()
            .zip(extents)
            .all(|(comp, &(samples, rows))| {
                samples <= comp.width_in_blocks as usize * DCTSIZE
                    && rows <= comp.height_in_blocks as usize * DCTSIZE
            });
    (!fits).then_some(RowRefusal {
        code: JERR_BUFFER_SIZE,
        parm: None,
        context: entry_point,
    })
}

/// Decode the planes for `jpeg_read_raw_data`, unless an earlier read did. The
/// entry point raises the failure, as after [`hp_take_or_init_12`].
fn raw_take_or_init_8(priv_state: &mut DecompressPrivate) -> Result<(), ClassicRaise> {
    const ENTRY_POINT: &str = "jpeg_read_raw_data";
    if priv_state.raw_image_cache.is_some() {
        return Ok(());
    }
    let bytes: &[u8] = source_of_read(&priv_state.source, &mut priv_state.last_error, ENTRY_POINT)?;
    let raw: libjpeg_turbo_rs::RawImage = libjpeg_turbo_rs::decompress_raw(bytes)
        .map_err(|e| record_native_error(&mut priv_state.last_error, ENTRY_POINT, &e))?;
    priv_state.raw_rows_consumed = vec![0usize; raw.num_components];
    priv_state.raw_image_cache = Some(raw);
    Ok(())
}

/// As [`raw_take_or_init_8`], for `jpeg12_read_raw_data`.
fn raw_take_or_init_12(priv_state: &mut DecompressPrivate) -> Result<(), ClassicRaise> {
    const ENTRY_POINT: &str = "jpeg12_read_raw_data";
    if priv_state.raw_image_cache_12.is_some() {
        return Ok(());
    }
    let bytes: &[u8] = source_of_read(&priv_state.source, &mut priv_state.last_error, ENTRY_POINT)?;
    let raw: libjpeg_turbo_rs::raw_data_12::RawImage12 =
        libjpeg_turbo_rs::raw_data_12::decompress_raw_12(bytes)
            .map_err(|e| record_native_error(&mut priv_state.last_error, ENTRY_POINT, &e))?;
    priv_state.raw_rows_consumed = vec![0usize; raw.num_components];
    priv_state.raw_image_cache_12 = Some(raw);
    Ok(())
}

/// `jpeg_read_raw_data(cinfo, data, max_lines) -> JDIMENSION`.
///
/// Delivers one iMCU row of raw component-plane data per call.
/// Supports 8-bit baseline and progressive JPEGs only. Returns 0 while the
/// source is suspended, behind the last row, and for a NULL `data`. Everything
/// else goes to `error_exit`: a decode that fails, another precision with
/// `JERR_BAD_PRECISION`, a lossless frame and a scaled start with
/// `JERR_NOTIMPL`, a read outside a raw-data output with `JERR_BAD_STATE` (see
/// [`raw_read_refusal`]), and a `max_lines` too small for one full iMCU row, or
/// planes larger than the header's (see [`raw_extent_refusal`]), with
/// `JERR_BUFFER_SIZE`.
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `data` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_read_raw_data(
    cinfo: *mut c_void,
    data: *mut *mut *mut u8,
    max_lines: JDimension,
) -> JDimension {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return 0,
        };

        // 8-bit gate: 12-bit callers should use `jpeg12_read_raw_data`.
        if c.data_precision > 8 {
            record_classic_error(
                &mut priv_state.last_error,
                "jpeg_read_raw_data",
                JERR_BAD_PRECISION,
                Some(c.data_precision),
            )
            .raise(cinfo);
            return 0;
        }

        if let Some(refusal) = raw_read_refusal(c, priv_state, "jpeg_read_raw_data") {
            record_classic_error(
                &mut priv_state.last_error,
                refusal.context,
                refusal.code,
                refusal.parm,
            )
            .raise(cinfo);
            return 0;
        }

        // P4-13: a suspending source's body may still be draining (normally
        // `jpeg_start_decompress` finished it, but a caller that reaches here
        // with `body_incomplete` must complete the drain before the raw cache
        // is built from `priv_state.source`). On suspension, return 0.
        if priv_state.body_incomplete {
            match finish_body_drain(c, priv_state) {
                Ok(true) => {}
                Ok(false) => return 0,
                Err(failure) => {
                    failure.raise(cinfo);
                    return 0;
                }
            }
        }

        // EOF sentinel: output_scanline >= output_height → return 0 (no error,
        // matches libjpeg's JWRN_TOO_MUCH_DATA path).
        if c.output_scanline >= c.output_height {
            return 0;
        }

        // Validate caller supplied a non-null array pointer.
        if data.is_null() {
            priv_state.last_error =
                CString::new("jpeg_read_raw_data: data pointer is NULL").unwrap_or_default();
            return 0;
        }

        // `jpeg_read_header` publishes `max_v_samp_factor` and
        // `min_DCT_v_scaled_size` (P4-303), so the read sizes the iMCU row as
        // upstream's `lines_per_iMCU_row` does without the optional calc
        // call. Per-component `v_samp_factor` comes from `comp_info` below.
        let max_vsf: usize = c.max_v_samp_factor as usize;
        // DCTSIZE stands in only if a caller zeroed the published field:
        // before any header, `output_height` is 0 and the read returned
        // above.
        let dct_size: usize = if c.min_DCT_v_scaled_size > 0 {
            c.min_DCT_v_scaled_size as usize
        } else {
            DCTSIZE
        };
        let rows_per_imcu: usize = max_vsf * dct_size;

        // Validate buffer size: caller must supply at least `rows_per_imcu` rows.
        if (max_lines as usize) < rows_per_imcu {
            priv_state.last_error = CString::new(format!(
            "jpeg_read_raw_data: JERR_BUFFER_SIZE — max_lines ({max_lines}) < rows_per_iMCU ({rows_per_imcu})"
        )).unwrap_or_default();
            // P4-100: the message already named this code; it never reached
            // `error_exit`, so a C consumer saw only a FALSE/0 return.
            invoke_error_exit(cinfo, JERR_BUFFER_SIZE);
            return 0;
        }

        // Lazy materialisation: decode the whole stream on the first call.
        if let Err(failure) = raw_take_or_init_8(priv_state) {
            failure.raise(cinfo);
            return 0;
        }

        let raw: &libjpeg_turbo_rs::RawImage =
            priv_state.raw_image_cache.as_ref().expect("decoded above");
        let num_components: usize = raw.num_components;

        // Build a local snapshot of plane sizes before the mutable borrow.
        let plane_widths: Vec<usize> = raw.plane_widths.clone();
        let plane_heights: Vec<usize> = raw.plane_heights.clone();
        let copy_extents: Vec<(usize, usize)> =
            raw_copy_extents(raw.width, raw.height, &plane_widths, &plane_heights);

        // The public `comp_info` array, which `jpeg_read_header` populated.
        let comp_info: &[JpegComponentInfoPublic] =
            if c.comp_info.is_null() || c.num_components as usize != num_components {
                &[]
            } else {
                // SAFETY: `jpeg_read_header` points `comp_info` at
                // `DecompressPrivate::comp_info_storage`, which holds
                // `num_components` entries.
                unsafe { std::slice::from_raw_parts(c.comp_info, num_components) }
            };
        if let Some(refusal) = raw_extent_refusal(comp_info, &copy_extents, "jpeg_read_raw_data") {
            // `error_exit` may jump out of this frame (P4-302).
            drop((plane_widths, plane_heights, copy_extents));
            record_classic_error(
                &mut priv_state.last_error,
                refusal.context,
                refusal.code,
                refusal.parm,
            )
            .raise(cinfo);
            return 0;
        }

        // For each component, copy `comp_v_samp_factor * dct_size` rows of
        // `copy_width` samples into the caller's row pointers, stopping at the
        // block-aligned extent the caller sized them to (P4-195).
        for (comp_idx, component) in comp_info.iter().enumerate() {
            let vsf: usize = component.v_samp_factor.max(1) as usize;
            let rows_this_call: usize = vsf * dct_size;
            let plane_width: usize = plane_widths.get(comp_idx).copied().unwrap_or(0);
            let (copy_width, copy_height): (usize, usize) =
                copy_extents.get(comp_idx).copied().unwrap_or((0, 0));
            let rows_already: usize = priv_state
                .raw_rows_consumed
                .get(comp_idx)
                .copied()
                .unwrap_or(0);

            // Get the outer pointer for this component: data[comp_idx].
            let comp_outer_ptr: *mut *mut u8 = unsafe { *data.add(comp_idx) };
            if comp_outer_ptr.is_null() {
                continue;
            }

            for row_in_imcu in 0..rows_this_call {
                let src_row: usize = rows_already + row_in_imcu;
                // Before the row pointer is read: the caller need not
                // provide storage for rows of entirely dummy blocks.
                if src_row >= copy_height {
                    break;
                }
                let dst_row_ptr: *mut u8 = unsafe { *comp_outer_ptr.add(row_in_imcu) };
                if dst_row_ptr.is_null() {
                    continue;
                }
                let src_plane: &[u8] = &raw.planes[comp_idx];
                let src_offset: usize = src_row * plane_width;
                let src_slice: &[u8] = &src_plane[src_offset..src_offset + copy_width];
                // SAFETY: the source is a checked slice of `copy_width`
                // samples; the caller sized each row to `width_in_blocks *
                // DCTSIZE` samples, which `copy_width` does not exceed
                // (`raw_extent_refusal`).
                unsafe {
                    std::ptr::copy_nonoverlapping(src_slice.as_ptr(), dst_row_ptr, copy_width);
                }
            }

            if let Some(consumed) = priv_state.raw_rows_consumed.get_mut(comp_idx) {
                *consumed += rows_this_call;
            }
        }

        let delivered: JDimension = rows_per_imcu as JDimension;
        c.output_scanline = c.output_scanline.saturating_add(delivered);
        priv_state.last_error = CString::new("No error").expect("static");
        delivered
    })
}

/// `jpeg12_read_raw_data(cinfo, data, max_lines) -> JDIMENSION`.
///
/// 12-bit counterpart to `jpeg_read_raw_data`. Delivers one iMCU row
/// of 12-bit samples per component into a JSAMPIMAGE16
/// (`*mut *mut *mut i16`) array. Lazily materialises the whole
/// stream through `libjpeg_turbo_rs::raw_data_12::decompress_raw_12`
/// on the first call and copies subsequent iMCU rows out of the
/// cached planes.
///
/// Returns `max_v_samp_factor * DCT_v_scaled_size` rows on success, and 0 as
/// `jpeg_read_raw_data` does. Everything else goes to `error_exit`: a decode
/// that fails, a wrong precision, a lossless frame, a read outside a raw-data
/// output, and a too-small `max_lines` or planes larger than the header's
/// (`JERR_BAD_PRECISION`, `JERR_NOTIMPL`, `JERR_BAD_STATE`,
/// `JERR_BUFFER_SIZE`).
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `data` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg12_read_raw_data(
    cinfo: *mut c_void,
    data: *mut *mut *mut i16,
    max_lines: JDimension,
) -> JDimension {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        let priv_state: &mut DecompressPrivate = match unsafe { priv_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return 0,
        };

        // 12-bit gate: only `data_precision == 12` reaches this entry
        // point; 8-bit callers should use `jpeg_read_raw_data`.
        if c.data_precision != 12 {
            priv_state.last_error = CString::new(format!(
                "jpeg12_read_raw_data: JERR_BAD_PRECISION (data_precision={} not 12)",
                c.data_precision
            ))
            .unwrap_or_default();
            // P4-100: the message already named this code; it never reached
            // `error_exit`, so a C consumer saw only a FALSE/0 return.
            invoke_error_exit(cinfo, JERR_BAD_PRECISION);
            return 0;
        }

        if let Some(refusal) = raw_read_refusal(c, priv_state, "jpeg12_read_raw_data") {
            record_classic_error(
                &mut priv_state.last_error,
                refusal.context,
                refusal.code,
                refusal.parm,
            )
            .raise(cinfo);
            return 0;
        }

        // As in `jpeg_read_raw_data`: 0 while the source is suspended.
        match finish_body_drain(c, priv_state) {
            Ok(true) => {}
            Ok(false) => return 0,
            Err(failure) => {
                failure.raise(cinfo);
                return 0;
            }
        }

        // EOF sentinel: output_scanline >= output_height → return 0
        // (matches libjpeg's JWRN_TOO_MUCH_DATA path).
        if c.output_scanline >= c.output_height {
            return 0;
        }

        if data.is_null() {
            priv_state.last_error =
                CString::new("jpeg12_read_raw_data: data pointer is NULL").unwrap_or_default();
            return 0;
        }

        let max_vsf: usize = c.max_v_samp_factor as usize;
        let dct_size: usize = if c.min_DCT_v_scaled_size > 0 {
            c.min_DCT_v_scaled_size as usize
        } else {
            DCTSIZE
        };
        let rows_per_imcu: usize = max_vsf * dct_size;

        if (max_lines as usize) < rows_per_imcu {
            priv_state.last_error = CString::new(format!(
            "jpeg12_read_raw_data: JERR_BUFFER_SIZE — max_lines ({max_lines}) < rows_per_iMCU ({rows_per_imcu})"
        )).unwrap_or_default();
            // P4-100: the message already named this code; it never reached
            // `error_exit`, so a C consumer saw only a FALSE/0 return.
            invoke_error_exit(cinfo, JERR_BUFFER_SIZE);
            return 0;
        }

        if let Err(failure) = raw_take_or_init_12(priv_state) {
            failure.raise(cinfo);
            return 0;
        }

        let raw: &libjpeg_turbo_rs::raw_data_12::RawImage12 =
            priv_state.raw_image_cache_12.as_ref().expect("decoded above");
        let num_components: usize = raw.num_components;

        let plane_widths: Vec<usize> = raw.plane_widths.clone();
        let plane_heights: Vec<usize> = raw.plane_heights.clone();
        let copy_extents: Vec<(usize, usize)> =
            raw_copy_extents(raw.width, raw.height, &plane_widths, &plane_heights);

        let comp_info: &[JpegComponentInfoPublic] =
            if c.comp_info.is_null() || c.num_components as usize != num_components {
                &[]
            } else {
                // SAFETY: as in `jpeg_read_raw_data`.
                unsafe { std::slice::from_raw_parts(c.comp_info, num_components) }
            };
        if let Some(refusal) = raw_extent_refusal(comp_info, &copy_extents, "jpeg12_read_raw_data")
        {
            // `error_exit` may jump out of this frame (P4-302).
            drop((plane_widths, plane_heights, copy_extents));
            record_classic_error(
                &mut priv_state.last_error,
                refusal.context,
                refusal.code,
                refusal.parm,
            )
            .raise(cinfo);
            return 0;
        }

        for (comp_idx, component) in comp_info.iter().enumerate() {
            let vsf: usize = component.v_samp_factor.max(1) as usize;
            let rows_this_call: usize = vsf * dct_size;
            let plane_width: usize = plane_widths.get(comp_idx).copied().unwrap_or(0);
            let (copy_width, copy_height): (usize, usize) =
                copy_extents.get(comp_idx).copied().unwrap_or((0, 0));
            let rows_already: usize = priv_state
                .raw_rows_consumed
                .get(comp_idx)
                .copied()
                .unwrap_or(0);

            let comp_outer_ptr: *mut *mut i16 = unsafe { *data.add(comp_idx) };
            if comp_outer_ptr.is_null() {
                continue;
            }

            for row_in_imcu in 0..rows_this_call {
                let src_row: usize = rows_already + row_in_imcu;
                // Before the row pointer is read, as in the 8-bit read
                // (P4-195).
                if src_row >= copy_height {
                    break;
                }
                let dst_row_ptr: *mut i16 = unsafe { *comp_outer_ptr.add(row_in_imcu) };
                if dst_row_ptr.is_null() {
                    continue;
                }
                let src_plane: &[i16] = &raw.planes[comp_idx];
                let src_offset: usize = src_row * plane_width;
                let src_slice: &[i16] = &src_plane[src_offset..src_offset + copy_width];
                // SAFETY: the source is a checked slice of `copy_width` i16
                // samples; the caller sized each row to `width_in_blocks *
                // DCTSIZE` items, which `copy_width` does not exceed
                // (`raw_extent_refusal`). The count is in *items*, so the
                // byte span is twice it.
                unsafe {
                    std::ptr::copy_nonoverlapping(src_slice.as_ptr(), dst_row_ptr, copy_width);
                }
            }

            if let Some(consumed) = priv_state.raw_rows_consumed.get_mut(comp_idx) {
                *consumed += rows_this_call;
            }
        }

        let delivered: JDimension = rows_per_imcu as JDimension;
        c.output_scanline = c.output_scanline.saturating_add(delivered);
        priv_state.last_error = CString::new("No error").expect("static");
        delivered
    })
}

// ---------------------------------------------------------------------------
// Incremental-input marker scanning (P4-13).
//
// These pure helpers let `jpeg_consume_input` drive a multi-scan stream in
// lock-step with a suspending source manager: `find_first_sos` reports when the
// accumulated bytes contain a complete header (through the first SOS), and
// `scan_next_boundary` walks the entropy-coded body to the next scan / EOI,
// returning `NeedMore` when the buffered prefix is too short — the signal to
// pull another chunk (or report `JPEG_SUSPENDED`).
// ---------------------------------------------------------------------------

// P4-58: the boundary scanner moved to the library crate
// (`libjpeg_turbo_rs::decode::boundary`) so the Rust-native incremental
// reader and this suspension core share one mechanism (P4-26). The
// types/functions below are re-imports of the identical code.
use libjpeg_turbo_rs::decode::boundary::{find_first_sos, scan_next_boundary, MarkerBoundary};

/// Hard ceiling on the accumulated body so a source that never delivers
/// EOI cannot grow the buffer without bound (P4-13).
const P4_13_MAX_BODY_BYTES: usize = 256 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Buffered-image-mode shim (P0-3 follow-on).
//
// Stock djpeg/cjpeg/jpegtran do not exercise these in the default
// configuration, but Pillow's downstream wrappers — and any caller
// that toggles `cinfo->buffered_image = TRUE` — resolve them at link
// time. We provide thin, non-buffered stubs that match the libjpeg
// contract for "buffered image mode disabled", which is the de-facto
// default. Concretely:
//   * `jpeg_consume_input` returns `JPEG_REACHED_SOS` from `DSTATE_READY`
//     for as long as the caller keeps polling before
//     `jpeg_start_decompress`, as upstream does, and `JPEG_REACHED_EOI`
//     from the post-start states because the upfront decoder has already
//     read the source end-to-end (P4-104, #468).
//   * `jpeg_input_complete` returns the `eoi_seen` flag those paths set —
//     upstream's `inputctl->eoi_reached`, not a function of the state.
//   * `jpeg_has_multiple_scans` reflects the bit recorded at
//     `jpeg_read_header` — `(comps_in_scan < num_components) ||
//     progressive_mode`, upstream's definition (`jdinput.c:153-156`).
//   * `jpeg_start_output` / `jpeg_finish_output` succeed for any scan
//     number during a buffered-image pass (the full image is decoded
//     eagerly), and refuse other states with `JERR_BAD_STATE` exactly as
//     upstream does (P4-104, #468).
//   * `jpeg_new_colormap` is a no-op (we don't ship the 1-pass
//     quantizer; quantize paths run through the higher-level Rust
//     library).
// ---------------------------------------------------------------------------

// `JPEG_SUSPENDED` already defined above (it shares the SUSPENDED=0
// code with `jpeg_read_header`); the SOS/EOI codes only exist on the
// `jpeg_consume_input` return path.
const JPEG_REACHED_SOS: c_int = 1;
const JPEG_REACHED_EOI: c_int = 2;

/// Publishes `DSTATE_SCANNING` when the P4-13 incremental drain reaches
/// EOI from a sub-SCANNING state. Since the P4-104 (#468) restructure,
/// `jpeg_input_complete` answers from `eoi_seen` rather than the state, so
/// this promotion no longer carries the polling-loop termination. It
/// remains because a caller that drove the whole body to EOI through
/// `jpeg_consume_input` alone must land in a state the rest of the
/// lifecycle treats as started — `jpeg_finish_decompress`'s guard accepts
/// `SCANNING`/`RAW_OK`/`STOPPING` and nothing below them (see the two call
/// sites in the drain).
///
/// `DSTATE_PRELOAD` is the one state that must not be promoted. Upstream
/// returns `JPEG_REACHED_EOI` from PRELOAD leaving the state alone
/// (`jdapimin.c`): the caller still owes the `jpeg_start_decompress` retry
/// that runs `output_pass_setup` and only then publishes `SCANNING` /
/// `RAW_OK`. Promoting here would advertise scanline-ready before the pass
/// that makes it true.
fn promote_to_scanning_after_eoi(c: &mut JpegDecompressPublic) {
    if c.global_state < DSTATE_SCANNING && c.global_state != DSTATE_PRELOAD {
        c.global_state = DSTATE_SCANNING;
    }
}

/// `jpeg_consume_input(cinfo) -> int` — see `jpeglib.h:1108`.
///
/// Stock libjpeg drives the input state machine here: callers may loop
/// until it returns `JPEG_REACHED_EOI`, expecting that headers get
/// parsed and `cinfo->global_state` advances. Returning
/// `JPEG_REACHED_EOI` unconditionally would let buffered/progressive
/// callers skip `jpeg_read_header` entirely and then read
/// uninitialised public fields. We therefore drive the state machine:
///
///   * `DSTATE_READY` → `JPEG_REACHED_SOS`, consuming nothing. Checked
///     first, before any other work. Upstream cannot advance past the
///     first SOS until `jpeg_start_decompress` is called, so every
///     later poll repeats this answer.
///   * `DSTATE_START` → invoke `jpeg_read_header` (returns
///     `JPEG_HEADER_OK`, or stays at `DSTATE_INHEADER` + returns
///     `JPEG_SUSPENDED` on a partial source). On success we land on
///     `DSTATE_READY` and report `JPEG_REACHED_SOS`, as upstream does.
///   * `DSTATE_INHEADER` → retry `jpeg_read_header` to resume from a
///     prior suspension; on success, as above.
///   * Anything past `DSTATE_READY` (post header-parse) → return
///     `JPEG_REACHED_EOI` because our shim buffers the entire stream
///     up front.
///
/// Both entry directions agree since the P4-104 (#468) closure: a direct
/// `jpeg_read_header` also lands on `DSTATE_READY`, so a poll that
/// follows either route reports `JPEG_REACHED_SOS` idempotently until
/// `jpeg_start_decompress` runs.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_consume_input(cinfo: *mut c_void) -> c_int {
    crate::unwind_guard!(raise cinfo, JPEG_SUSPENDED, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return JPEG_SUSPENDED,
        };

        // Upstream's `DSTATE_READY` arm, and it must be the *first* thing
        // here — ahead of the body-drain block as well as the header
        // short-circuit below. `jdapimin.c` returns `JPEG_REACHED_SOS` from
        // READY and consumes nothing: "Can't advance past first SOS until
        // start_decompress is called."
        //
        // Ahead of the drain specifically because a suspending source can
        // reach its first SOS with `body_incomplete` still set. Polling from
        // READY would then call `fill_input_buffer`, drain the body and report
        // EOI — consuming bytes upstream would not have touched, before the
        // caller has decided whether to decode at all.
        if c.global_state == DSTATE_READY {
            return JPEG_REACHED_SOS;
        }

        // A parsed header no longer needs a short-circuit of its own: the
        // READY arm above is what stops the parser re-running and clobbering
        // the caller's post-header tweaks (out_color_space, comp_info,
        // quantize_colors, …), because that is the state a successful parse
        // lands on from either entry point (P4-104, #468).
        let priv_ptr: *mut c_void = decompress_private_of(c);

        // P4-13: a suspending source delivered the header (through the first
        // SOS) but not yet the whole body. Drive the remaining body in lock-step
        // with the source manager: report the next scan boundary, or
        // `JPEG_SUSPENDED` when the source is dry, exactly as upstream
        // `consume_input` does. `c` and the private state live in disjoint
        // allocations, so holding both `&mut` here matches the established
        // pattern (`jpeg_start_decompress`).
        if let Some(priv_state) = unsafe { priv_from_ptr(priv_ptr) } {
            if priv_state.body_incomplete {
                loop {
                    let cursor: usize = priv_state.body_scan_cursor;
                    let boundary: MarkerBoundary = match priv_state.source.as_bytes() {
                        Some(b) => scan_next_boundary(b, cursor),
                        None => MarkerBoundary::NeedMore(cursor),
                    };
                    match boundary {
                        MarkerBoundary::Sos(off) => {
                            priv_state.body_scan_cursor = off;
                            // Mirror upstream: each consumed SOS advances the
                            // public scan counter (read_header set it to 1 at
                            // the first SOS), so a buffered-image consumer that
                            // reads `input_scan_number` / passes it to
                            // `jpeg_start_output` stays in lock-step.
                            c.input_scan_number = c.input_scan_number.saturating_add(1);
                            return JPEG_REACHED_SOS;
                        }
                        MarkerBoundary::Eoi(off) => {
                            priv_state.body_scan_cursor = off;
                            priv_state.eoi_seen = true;
                            priv_state.body_incomplete = false;
                            promote_to_scanning_after_eoi(c);
                            // Body complete: refresh marker_list so a caller that
                            // only drains via consume_input still sees inter-scan
                            // APP/COM markers (P4-13).
                            rebuild_marker_list_from_source(c, priv_state);
                            return JPEG_REACHED_EOI;
                        }
                        MarkerBoundary::NeedMore(resume) => {
                            // Resume the next scan from where this one stalled so
                            // a small-packet source doesn't rescan O(n²).
                            priv_state.body_scan_cursor = resume;
                            let pull: PullResult = match priv_state.source.as_owned_mut() {
                                // SAFETY: `c` and `priv_state` are disjoint
                                // allocations; the fill callback touches only the
                                // caller's source manager, never `buf`.
                                Some(buf) => unsafe { pull_more_from_source_mgr(c, buf) },
                                None => return JPEG_SUSPENDED,
                            };
                            match pull {
                                PullResult::Progressed => {
                                    if priv_state.source.as_bytes().map_or(0, <[u8]>::len)
                                        > P4_13_MAX_BODY_BYTES
                                    {
                                        // Cap tripped: clear `body_incomplete` so a
                                        // retry can't re-enter this loop and append
                                        // past the cap (bounds memory; terminal).
                                        // Set `eoi_seen` so the terminal state also
                                        // answers `jpeg_input_complete` TRUE — the
                                        // documented polling loop must terminate
                                        // even for a caller that ignores the raised
                                        // error (P4-104, #468).
                                        priv_state.body_incomplete = false;
                                        priv_state.eoi_seen = true;
                                        // Terminal, so raise rather than report
                                        // suspension — see the matching branch in
                                        // `finish_body_drain`. `JPEG_SUSPENDED` is
                                        // still the return value for a caller whose
                                        // `error_exit` returns instead of unwinding.
                                        let cinfo_ptr: *mut c_void =
                                            (c as *mut JpegDecompressPublic).cast::<c_void>();
                                        record_classic_error(
                                            &mut priv_state.last_error,
                                            "jpeg_consume_input: suspended body exceeds the \
                                             256 MiB buffering cap",
                                            JERR_OUT_OF_MEMORY,
                                            Some(OOM_CASE_SUSPENDED_BODY_CAP),
                                        )
                                        .raise(cinfo_ptr);
                                        return JPEG_SUSPENDED;
                                    }
                                    continue;
                                }
                                PullResult::Suspended => return JPEG_SUSPENDED,
                                PullResult::Ended => {
                                    // Stream ended without an EOI (truncated).
                                    // Mark the body complete so the buffered
                                    // decode can run best-effort, matching the
                                    // lenient drain that `drain_caller_source_mgr`
                                    // applies to a callback-less source.
                                    priv_state.eoi_seen = true;
                                    priv_state.body_incomplete = false;
                                    promote_to_scanning_after_eoi(c);
                                    rebuild_marker_list_from_source(c, priv_state);
                                    return JPEG_REACHED_EOI;
                                }
                            }
                        }
                    }
                }
            }
        }

        match c.global_state {
            // Upstream (`jdapimin.c`): "Can't advance past first SOS until
            // start_decompress is called." The poll is idempotent here — this
            // is the repeated-call guard P4-104 asks for, and it is what keeps
            // a `while (!jpeg_input_complete()) jpeg_consume_input();` loop
            // from mistaking a parsed header for a consumed datastream.
            DSTATE_READY => JPEG_REACHED_SOS,
            DSTATE_START | DSTATE_INHEADER => {
                // `require_image=FALSE`: stock libjpeg's `jpeg_consume_input`
                // accepts a tables-only abbreviated datastream as a valid
                // input — it returns `JPEG_REACHED_EOI` rather than raising
                // `JERR_NO_IMAGE` (which is the public `jpeg_read_header(…,
                // require_image=TRUE)` contract). Passing `0` here lets the
                // tables-only branch return `JPEG_HEADER_TABLES_ONLY`, which
                // the match arm below maps to `JPEG_REACHED_EOI`.
                let result: c_int = unsafe {
                    jpeg_read_header(cinfo, /*require_image=*/ 0)
                };
                // Re-read the state because `jpeg_read_header` mutated it.
                let c2: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
                    Some(c) => c,
                    None => return JPEG_SUSPENDED,
                };
                match result {
                    JPEG_HEADER_OK => {
                        // Upstream lands on `DSTATE_READY` here
                        // (`jdapimin.c`: "Set global state: ready for
                        // start_decompress"), and the `DSTATE_READY` arm below
                        // then returns `JPEG_REACHED_SOS` for every later poll
                        // without advancing — "can't advance past first SOS
                        // until start_decompress is called".
                        //
                        // This used to jump to `DSTATE_SCANNING`, which made
                        // the *second* poll report `JPEG_REACHED_EOI` where
                        // upstream reports `SOS` indefinitely. Measured, both
                        // baseline and progressive: see P4-104's divergence
                        // map.
                        c2.global_state = DSTATE_READY;
                        JPEG_REACHED_SOS
                    }
                    JPEG_HEADER_TABLES_ONLY => {
                        // Mirror stock libjpeg's `inputctl->eoi_reached = TRUE`
                        // for tables-only inputs directly on the flag
                        // `jpeg_input_complete` now answers from (P4-104,
                        // #468). The state stays where `jpeg_read_header`
                        // left it, as upstream's does.
                        if let Some(p) = unsafe { priv_from_ptr(priv_ptr) } {
                            p.eoi_seen = true;
                        }
                        JPEG_REACHED_EOI
                    }
                    _ => JPEG_SUSPENDED,
                }
            }
            // Post-start states (SCANNING/RAW_OK, buffered passes, RDCOEFS,
            // STOPPING) with a complete body — `body_incomplete` returned
            // above. The eager decode has already absorbed the datastream,
            // which is upstream's `consume_input` driving the input
            // controller to EOI; record the flag it would have set so
            // `jpeg_input_complete` answers as `eoi_reached` does
            // (P4-104, #468).
            _ => {
                if let Some(p) = unsafe { priv_from_ptr(priv_ptr) } {
                    p.eoi_seen = true;
                }
                JPEG_REACHED_EOI
            }
        }
    })
}

/// `jpeg_input_complete(cinfo) -> boolean` — see `jpeglib.h:1106`.
///
/// A state outside `DSTATE_START..=DSTATE_STOPPING` raises `JERR_BAD_STATE`,
/// as upstream does — telling a caller "keep polling" about a corrupt `cinfo`
/// is the opposite of what it needs.
///
/// The answer is `eoi_seen`, which since the P4-104 (#468) restructure means
/// exactly what upstream's `inputctl->eoi_reached` means: FALSE after a bare
/// header parse or `jpeg_start_decompress` alone, TRUE once the datastream's
/// EOI is absorbed (post-start `jpeg_consume_input`, the P4-13 incremental
/// drain, a tables-only parse, `jpeg_finish_output`, or a successful
/// `jpeg_finish_decompress`), surviving finish and abort, and cleared when
/// the next datastream's parse begins.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_input_complete(cinfo: *mut c_void) -> CBoolean {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        // Upstream's guard is a *range*, and the failure is an error, not a
        // `FALSE` (`jdapimin.c`):
        //
        //     if (global_state < DSTATE_START || global_state > DSTATE_STOPPING)
        //       ERREXIT1(cinfo, JERR_BAD_STATE, global_state);
        //     return cinfo->inputctl->eoi_reached;
        //
        // Note what it does *not* do: derive the answer from the state. This
        // used to return `state >= DSTATE_SCANNING && !body_incomplete`, which
        // only worked because `jpeg_consume_input` jumped to SCANNING on
        // header completion — a hack that in turn blocked modelling
        // `DSTATE_READY` (P4-104). Both were undone by the P4-104 (#468)
        // restructure: `consume_input` follows upstream's state dispatch, so
        // `eoi_seen` reaches EOI at the moments upstream reaches it and can
        // be the answer.
        if c.global_state < DSTATE_START || c.global_state > DSTATE_STOPPING {
            invoke_error_exit_parm(cinfo, JERR_BAD_STATE, c.global_state);
            return 0;
        }
        // The answer IS the EOI flag now, exactly as upstream returns
        // `inputctl->eoi_reached` (P4-104, #468): set when the datastream's
        // EOI is absorbed — by the post-start `jpeg_consume_input` arm, the
        // P4-13 incremental drain, a tables-only parse, `jpeg_finish_output`,
        // or `jpeg_finish_decompress` — cleared only when the next
        // datastream's parse begins, and left alone by finish and abort. The
        // `P4_13_MAX_BODY_BYTES` cap exit sets it too, so the documented
        // polling loop terminates even for the caller that ignores the
        // raised error (the hang an earlier eoi-keyed draft had).
        let priv_ptr: *mut c_void = decompress_private_of(c);
        if let Some(p) = unsafe { priv_from_ptr(priv_ptr) } {
            if p.eoi_seen && !p.body_incomplete {
                return 1;
            }
        }
        0
    })
}

/// `jpeg_has_multiple_scans(cinfo) -> boolean`.
///
/// Returns upstream's `has_multiple_scans` bit as recorded at
/// `jpeg_read_header`: `(comps_in_scan < num_components) ||
/// progressive_mode` (`jdinput.c:153-156`, reported by
/// `jdapimin.c::jpeg_has_multiple_scans`). TRUE for non-interleaved
/// *sequential* streams too — `progressive_mode` alone misses those.
/// Falls back to `progressive_mode` when no private state exists (a
/// cinfo this shim did not create).
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_has_multiple_scans(cinfo: *mut c_void) -> CBoolean {
    crate::unwind_guard!(raise cinfo, 0, {
        let priv_ptr: *mut c_void = decompress_private_raw(cinfo);
        if let Some(p) = unsafe { priv_from_ptr(priv_ptr) } {
            if p.has_multiple_scans {
                return 1;
            }
        }
        match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c.progressive_mode,
            None => 0,
        }
    })
}

/// `jpeg_start_output(cinfo, scan_number) -> boolean` — buffered-image
/// multi-pass output entry. Guards the state as upstream does (see the
/// body): outside a buffered-image pass the call raises `JERR_BAD_STATE`
/// rather than succeeding. Inside one, any scan number succeeds because we
/// always hold the fully decoded image. Records `scan_number` into
/// `cinfo->output_scan_number` as upstream does, so the documented
/// buffered-image loop (which stops once
/// `jpeg_input_complete() && input_scan_number == output_scan_number`)
/// terminates for the P4-13 suspending path where `input_scan_number`
/// advances per scan.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_start_output(cinfo: *mut c_void, scan_number: c_int) -> CBoolean {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        // Upstream's guard (`jdapistd.c:747-749`): legal only in
        // buffered-image mode between passes — this shim publishes
        // SCANNING/RAW_OK for that mode (the P4-13 note). A non-buffered
        // caller, or one that never started decompression, gets
        // `JERR_BAD_STATE` with the state as the parameter (measured:
        // stock refuses a post-header call with `err 21 parm 202`, #468
        // review probe r4). P4-104.
        let state: c_int = c.global_state;
        let in_pass: bool = state == DSTATE_SCANNING || state == DSTATE_RAW_OK;
        if !(in_pass && c.buffered_image != 0) {
            let priv_ptr: *mut c_void = decompress_private_of(c);
            if let Some(p) = unsafe { priv_from_ptr(priv_ptr) } {
                record_classic_error(
                    &mut p.last_error,
                    "jpeg_start_output: improper call sequence",
                    JERR_BAD_STATE,
                    Some(state),
                )
                .raise(cinfo);
            }
            return 0;
        }
        c.output_scan_number = scan_number;
        1
    })
}

/// `jpeg_finish_output(cinfo) -> boolean` — buffered-image multi-pass
/// finish. Guards the state as upstream does, then records the EOI flag
/// the input absorption would have set (see the body).
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_finish_output(cinfo: *mut c_void) -> CBoolean {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        // Upstream's guard (`jdapistd.c:771-780`): legal only during a
        // buffered-image output pass — this shim publishes SCANNING/RAW_OK
        // for that mode (the P4-13 note) — or from `DSTATE_BUFPOST` on a
        // suspension repeat. Anything else raises `JERR_BAD_STATE`
        // (measured: stock refuses a post-header call with
        // `err 21 parm 202`, #468 review probe s3). P4-104.
        let state: c_int = c.global_state;
        let in_pass: bool = state == DSTATE_SCANNING || state == DSTATE_RAW_OK;
        if !(in_pass && c.buffered_image != 0) && state != DSTATE_BUFPOST {
            let priv_ptr: *mut c_void = decompress_private_of(c);
            if let Some(p) = unsafe { priv_from_ptr(priv_ptr) } {
                record_classic_error(
                    &mut p.last_error,
                    "jpeg_finish_output: improper call sequence",
                    JERR_BAD_STATE,
                    Some(state),
                )
                .raise(cinfo);
            }
            return 0;
        }
        // Upstream absorbs input to the next scan boundary or EOI. This
        // shim's eager decode has already absorbed a complete body, so
        // record the EOI flag — the documented buffered-image loop
        // terminates on `jpeg_input_complete`, which answers from it
        // (P4-104, #468). Known divergence, recorded in the P4-104 closure:
        // on a *multi-scan* buffered stream stock walks the passes
        // (`eoi_reached` stays FALSE until the last), while the eager model
        // reports EOI after the first pass — buffered-image pass semantics
        // belong to P4-13/P4-26. A still-draining P4-13 body keeps the flag
        // with the drain.
        let priv_ptr: *mut c_void = decompress_private_of(c);
        if let Some(p) = unsafe { priv_from_ptr(priv_ptr) } {
            if !p.body_incomplete {
                p.eoi_seen = true;
            }
        }
        1
    })
}

/// `jpeg_new_colormap(cinfo)` — buffered-image colormap update. We
/// don't ship the upstream 1-pass color quantizer, so this is a no-op.
///
/// # Safety
///
/// C ABI entry point. `_cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_new_colormap(_cinfo: *mut c_void) {
    crate::unwind_guard!((), {})
}

// ---------------------------------------------------------------------------
// Abort / generic destroy entry points (P0-3 follow-on).
//
// These names are part of the documented public ABI; downstream
// callers resolve them through `dlsym` for their teardown paths.
// `jpeg_abort_*` reset state without freeing the cinfo allocation;
// `jpeg_destroy` is the polymorphic wrapper that dispatches based on
// `cinfo->is_decompressor`.
// ---------------------------------------------------------------------------

/// `jpeg_abort_compress(cinfo)` — reset compress state for reuse.
///
/// Upstream `jpeg_abort_compress` returns the compressor to
/// `CSTATE_START`, drops any per-pass scratch state, and clears
/// pending coefficient handles so the same `cinfo` can be reused for
/// a new image. Without this, error-recovery flows that abort a
/// partial encode and re-issue `jpeg_start_compress` would observe
/// stale `next_scanline` / pixel buffers from the failed run, and a
/// reuse without `jpeg_write_icc_profile` would still emit the
/// aborted run's APP2 ICC chunks.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_abort_compress(cinfo: *mut c_void) {
    crate::unwind_guard!((), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        if let Some(p) = unsafe { priv_compress_from_ptr(priv_ptr) } {
            p.have_started = false;
            p.tables_only = false;
            p.pixels_u8.clear();
            p.pixels_u16.clear();
            p.pending_markers.clear();
            // Drop the pending ICC profile too — otherwise a reuse path
            // that re-runs encode without `jpeg_write_icc_profile` would
            // still inject the aborted image's APP2 ICC chunks.
            p.icc_profile = None;
            p.pending_coef_arrays = std::ptr::null();
            // Upstream keeps the destination manager across abort so a second
            // image can be written without re-calling `jpeg_stdio_dest` /
            // `jpeg_mem_dest` (jdatadst.c:211-213). Keep it — but clear any
            // failure it recorded, or the aborted image's I/O error would be
            // reported against the next one.
            if let Some(mgr) = p.dest_mgr.as_ref() {
                // SAFETY: the live published manager, written through its own
                // pointer; no destination callback is running.
                unsafe { (*mgr.as_ptr()).pending_error = None };
            }
        }
        c.global_state = CSTATE_START;
        c.next_scanline = 0;
    })
}

/// `jpeg_abort_decompress(cinfo)` — reset decompress state for reuse.
///
/// Drops the cached decode + coefficient arrays, clears any source
/// bridged from a caller-installed `cinfo->src`, and returns
/// `global_state` to `DSTATE_START` so a follow-up
/// `jpeg_read_header` re-runs the source bridge against whatever
/// new source the caller has installed.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_abort_decompress(cinfo: *mut c_void) {
    crate::unwind_guard!((), {
        let c: &mut JpegDecompressPublic = match unsafe { cinfo_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = decompress_private_of(c);
        if let Some(p) = unsafe { priv_from_ptr(priv_ptr) } {
            p.drop_rows();
            // Unhook the foreign array from the global side table BEFORE
            // dropping the `CoefHandle` it was registered against; if we
            // dropped the handle first, a follow-up
            // `jpeg_write_coefficients(other_dst, our_array_ptr)` could
            // hit the side table and dereference freed memory.
            //
            // Then release the JPOOL_IMAGE allocations that backed the
            // foreign barray array. See the matching comment in
            // `jpeg_finish_decompress` for the rationale (codex round-8
            // review of b7f690d — without this the abort path leaks the
            // previous image's virtual arrays).
            if !p.coef_array_ptr.is_null() {
                coef_unregister_array(p.coef_array_ptr as *const c_void);
                p.coef_array_ptr = std::ptr::null_mut();
                release_decompress_image_pool(cinfo, c.mem);
            }
            p.coefficients = None;
            // Drop any source bytes bridged from the previous run so
            // `jpeg_read_header` re-bridges from the (possibly new)
            // `cinfo->src` next time. Also clear the bridge resume buffer
            // so a non-blocking source from a future image doesn't
            // accidentally resume in the middle of an unrelated stream.
            // A window over the drained stdio buffer moves to the post-EOI
            // leftover first, as at finish (P4-164 gap 1, #742). Mid-image
            // that is past where stock's window sits: the drain already read
            // through the EOI (gap 4).
            retire_window_over_owned_source(p);
            p.source = JpegSource::None;
            p.bridge_partial.clear();
            // Force a re-parse of the next image's header.
            p.header_parsed_ok = false;
            // P4-13 incremental-input state, reset on abort. `eoi_seen` is
            // deliberately NOT cleared: upstream's `jpeg_abort` leaves
            // `inputctl->eoi_reached` alone — it is cleared when the next
            // datastream's parse begins (`jpeg_read_header` from
            // `DSTATE_START`), and `jpeg_input_complete` must keep answering
            // TRUE after a finish whose internal abort ran (P4-104, #468).
            p.body_incomplete = false;
            p.body_scan_cursor = 0;
            c.input_scan_number = 0;
            // Drop the previous image's saved-marker linked list. Stock
            // libjpeg-turbo's `jpeg_abort` releases `JPOOL_IMAGE` (which
            // backs `marker_list`) and the next `jpeg_read_header` starts
            // with a clean slate. We mirror that here so a follow-up
            // `jpeg_read_header` that fails early (returns
            // `JPEG_SUSPENDED` before reaching the marker builder) cannot
            // leave `cinfo->marker_list` pointing at the previous image's
            // markers — caught by the post-implementation review.
            c.marker_list = std::ptr::null_mut();
            p.marker_list_storage.clear();
        }
        c.global_state = DSTATE_START;
        c.output_scanline = 0;
    })
}

/// `jpeg_abort(cinfo)` — common-struct abort. Dispatches on the
/// `is_decompressor` flag of the common prefix: byte 32 on 64-bit targets,
/// 16 on 32-bit ones.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_abort(cinfo: *mut c_void) {
    crate::unwind_guard!((), {
        // Both struct prefixes carry `is_decompressor` at
        // `COMMON_IS_DECOMPRESSOR_OFFSET` (asserted equal for the two mirrors
        // at every pointer width), so it is read through the prefix before
        // the shim knows which mirror it was handed.
        if cinfo.is_null() {
            return;
        }
        // `mem` first, and through the common prefix. A create rejected by
        // the P4-110 ABI guards has initialized *only* `mem` — the caller
        // itself set just `err` — so `is_decompressor` is indeterminate, and
        // reading it to pick a teardown path would be an uninitialized read on
        // the exact path a caller's error handler takes. `mem` is nulled
        // before those guards precisely so this test is available.
        if common_mem_is_null(cinfo, COMMON_MEM_OFFSET) {
            return;
        }
        let is_decompressor: CBoolean = unsafe {
            *(cinfo as *const u8)
                .add(COMMON_IS_DECOMPRESSOR_OFFSET)
                .cast::<CBoolean>()
        };
        if is_decompressor != 0 {
            unsafe { jpeg_abort_decompress(cinfo) };
        } else {
            unsafe { jpeg_abort_compress(cinfo) };
        }
    })
}

/// `jpeg_destroy(cinfo)` — common-struct destroy. Same dispatch as
/// `jpeg_abort`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_destroy(cinfo: *mut c_void) {
    crate::unwind_guard!((), {
        if cinfo.is_null() {
            return;
        }
        // `mem` first, and through the common prefix. A create rejected by
        // the P4-110 ABI guards has initialized *only* `mem` — the caller
        // itself set just `err` — so `is_decompressor` is indeterminate, and
        // reading it to pick a teardown path would be an uninitialized read on
        // the exact path a caller's error handler takes. `mem` is nulled
        // before those guards precisely so this test is available.
        if common_mem_is_null(cinfo, COMMON_MEM_OFFSET) {
            return;
        }
        let is_decompressor: CBoolean = unsafe {
            *(cinfo as *const u8)
                .add(COMMON_IS_DECOMPRESSOR_OFFSET)
                .cast::<CBoolean>()
        };
        if is_decompressor != 0 {
            unsafe { jpeg_destroy_decompress(cinfo) };
        } else {
            unsafe { jpeg_destroy_compress(cinfo) };
        }
    })
}

// ---------------------------------------------------------------------------
// Allocation helpers (P0-3 follow-on / P0-4 prep).
//
// Any caller that builds quant/huff tables on the fly resolves these;
// stock `jpegtran` reaches `jpeg_alloc_quant_table` through
// `jpeg_copy_critical_parameters`. They allocate a zero-initialised
// `JQUANT_TBL` / `JHUFF_TBL` from the permanent pool of the cinfo's
// memory manager, which `jpeg_destroy_*` releases; the global-allocator
// fallback is documented on `alloc_through_memmgr_or_heap`.
// ---------------------------------------------------------------------------

/// Allocate `size` zero-initialised bytes through `cinfo->mem->alloc_small`
/// in the permanent pool, so `jpeg_destroy_*` can free the storage by
/// releasing the pool. Falls back to the global allocator when `cinfo` is
/// NULL or the memory manager isn't installed (pre-create callers), and
/// also when the manager has no `alloc_small` or it returns NULL (the
/// shim's own does on failure, P4-323); the leak there is documented.
///
/// Both `j_compress_ptr` and `j_decompress_ptr` carry `mem` at
/// [`COMMON_MEM_OFFSET`] of the common prefix, so this function works for
/// either side. It was a literal 8 until P4-333, right on 64-bit targets
/// only: on a 32-bit one that byte is `progress`.
unsafe fn alloc_through_memmgr_or_heap(cinfo: *mut c_void, size: usize) -> *mut u8 {
    if !cinfo.is_null() {
        // SAFETY: caller asserts `cinfo` points to a libjpeg cinfo
        // whose common prefix matches our `JpegDecompressPublic` /
        // `JpegCompressPublic` mirrors. `mem` lives at
        // `COMMON_MEM_OFFSET`, `size_of::<*mut c_void>()` (immediately after
        // `err`), which the `const` block beside it checks for both mirrors
        // at every pointer width.
        let mem_field: *const *mut c_void = unsafe {
            (cinfo as *const u8)
                .add(COMMON_MEM_OFFSET)
                .cast::<*mut c_void>()
        };
        let mem_ptr: *mut c_void = unsafe { *mem_field };
        if !mem_ptr.is_null() {
            // SAFETY: mem_ptr is a `JpegMemoryMgr` per our
            // create_memory_mgr contract.
            let mem: &memmgr::JpegMemoryMgr =
                unsafe { &*(mem_ptr as *const memmgr::JpegMemoryMgr) };
            if let Some(alloc_small) = mem.alloc_small {
                // SAFETY: caller-provided alloc_small honoring the
                // libjpeg `void *(j_common_ptr, int, size_t)` proto.
                let raw: *mut c_void = unsafe { alloc_small(cinfo, memmgr::JPOOL_PERMANENT, size) };
                if !raw.is_null() {
                    // libjpeg's alloc_small does not zero-fill; do it here.
                    unsafe {
                        std::ptr::write_bytes(raw as *mut u8, 0, size);
                    }
                    return raw as *mut u8;
                }
            }
        }
    }
    // Fallback: global allocator (the destroy path won't free this,
    // which is acceptable for the rare pre-create / no-mem case
    // libjpeg itself does not formally support).
    let layout: std::alloc::Layout =
        std::alloc::Layout::from_size_align(size, std::mem::align_of::<u64>())
            .unwrap_or_else(|_| std::alloc::Layout::from_size_align(size, 8).unwrap());
    // SAFETY: layout has size>0 (struct sizes used here are >0).
    unsafe { std::alloc::alloc_zeroed(layout) }
}

/// `jpeg_alloc_quant_table(cinfo) -> JQUANT_TBL*`. The returned table
/// is zero-initialised per upstream contract (`sent_table = FALSE`).
/// Allocated through `cinfo->mem->alloc_small(JPOOL_PERMANENT, …)` so
/// the table is released by `jpeg_destroy_*` along with the rest of
/// the permanent pool; this matches upstream `jpeg_alloc_quant_table`
/// at `references/libjpeg-turbo/src/jcomapi.c`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_alloc_quant_table(cinfo: *mut c_void) -> *mut JQuantTblPublic {
    crate::unwind_guard!(std::ptr::null_mut(), {
        // SAFETY: passing through to the memory manager owned by the
        // caller's `cinfo`.
        let raw: *mut u8 =
            unsafe { alloc_through_memmgr_or_heap(cinfo, std::mem::size_of::<JQuantTblPublic>()) };
        raw.cast::<JQuantTblPublic>()
    })
}

/// `jpeg_alloc_huff_table(cinfo) -> JHUFF_TBL*`. Zero-initialised.
/// Allocated via the memory manager — see `jpeg_alloc_quant_table`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_alloc_huff_table(cinfo: *mut c_void) -> *mut JHuffTblPublic {
    crate::unwind_guard!(std::ptr::null_mut(), {
        // SAFETY: passing through to the memory manager owned by the
        // caller's `cinfo`.
        let raw: *mut u8 =
            unsafe { alloc_through_memmgr_or_heap(cinfo, std::mem::size_of::<JHuffTblPublic>()) };
        raw.cast::<JHuffTblPublic>()
    })
}

// ---------------------------------------------------------------------------
// Compile-time layout assertions. If the `JpegDecompressPublic` prefix
// shifts unexpectedly, force a build failure so we notice before a
// consumer's offsets desync.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Compile-time offset assertions for the decompress struct.
//
// These assertions enforce that `JpegDecompressPublic` is a byte-exact ABI
// mirror of libjpeg's `struct jpeg_decompress_struct` (JPEG_LIB_VERSION=80)
// on LP64 targets (Linux x86_64 / macOS arm64 / macOS x86_64). On 32-bit
// or ILP32 targets these exact offsets would differ due to pointer-size
// changes, so we only assert on 64-bit hosts.
//
// The expected offsets were computed by compiling a minimal C program
// that includes `jpeglib.h` with `JPEG_LIB_VERSION = 80` and prints
// `offsetof` for each field; they match libjpeg-turbo 3.1.2's LP64
// layout.
// ---------------------------------------------------------------------------

const _: () = {
    // `err` must be at offset 0 so `cinfo.err = jpeg_std_error(&err);`
    // (which compiles to a pointer store at offset 0) remains correct.
    assert!(std::mem::offset_of!(JpegDecompressPublic, err) == 0);
    // Common fields follow in libjpeg order.
    assert!(std::mem::offset_of!(JpegDecompressPublic, is_decompressor) > 0);
    // At least a bounded sanity check.
    assert!(std::mem::size_of::<JpegDecompressPublic>() <= 4096);
};

#[cfg(all(target_pointer_width = "64", not(windows)))]
const _: () = {
    use std::mem::offset_of;

    // Common fields (shared with compress).
    assert!(offset_of!(JpegDecompressPublic, err) == 0);
    assert!(offset_of!(JpegDecompressPublic, mem) == 8);
    assert!(offset_of!(JpegDecompressPublic, progress) == 16);
    assert!(offset_of!(JpegDecompressPublic, client_data) == 24);
    assert!(offset_of!(JpegDecompressPublic, is_decompressor) == 32);
    assert!(offset_of!(JpegDecompressPublic, global_state) == 36);

    // Decompressor-specific.
    assert!(offset_of!(JpegDecompressPublic, src) == 40);
    assert!(offset_of!(JpegDecompressPublic, image_width) == 48);
    assert!(offset_of!(JpegDecompressPublic, image_height) == 52);
    assert!(offset_of!(JpegDecompressPublic, num_components) == 56);
    assert!(offset_of!(JpegDecompressPublic, jpeg_color_space) == 60);
    assert!(offset_of!(JpegDecompressPublic, out_color_space) == 64);
    assert!(offset_of!(JpegDecompressPublic, scale_num) == 68);
    assert!(offset_of!(JpegDecompressPublic, scale_denom) == 72);
    // `output_gamma` is a double — aligned to 8 and placed at offset 80.
    assert!(offset_of!(JpegDecompressPublic, output_gamma) == 80);
    assert!(offset_of!(JpegDecompressPublic, buffered_image) == 88);
    assert!(offset_of!(JpegDecompressPublic, raw_data_out) == 92);

    // Output-description group.
    assert!(offset_of!(JpegDecompressPublic, quantize_colors) == 108);

    // Key "djpeg needs this" offsets. These are the offsets real stock
    // `djpeg` reads before aborting with `JERR_BAD_PRECISION` if they
    // don't match the real libjpeg layout. Keeping these pinned here
    // catches any future struct-shape drift immediately.
    //
    // Expected LP64 offsets (verified against libjpeg-turbo 3.1.2 built
    // with `JPEG_LIB_VERSION = 80`):
    //
    //  output_iMCU_row .......... 184
    //  [4 bytes pad]
    //  coef_bits  ............... 192
    //  quant_tbl_ptrs[0]  ....... 200
    //  dc_huff_tbl_ptrs[0]  ..... 232
    //  ac_huff_tbl_ptrs[0]  ..... 264
    //  data_precision  .......... 296
    //  [4 bytes pad]
    //  comp_info  ............... 304
    //  is_baseline  ............. 312 (JPEG_LIB_VERSION >= 80)
    //  progressive_mode  ........ 316
    //  arith_code  .............. 320
    assert!(offset_of!(JpegDecompressPublic, coef_bits) == 192);
    assert!(offset_of!(JpegDecompressPublic, quant_tbl_ptrs) == 200);
    assert!(offset_of!(JpegDecompressPublic, dc_huff_tbl_ptrs) == 232);
    assert!(offset_of!(JpegDecompressPublic, ac_huff_tbl_ptrs) == 264);
    assert!(offset_of!(JpegDecompressPublic, data_precision) == 296);
    assert!(offset_of!(JpegDecompressPublic, comp_info) == 304);
    assert!(offset_of!(JpegDecompressPublic, is_baseline) == 312);
    assert!(offset_of!(JpegDecompressPublic, progressive_mode) == 316);
    assert!(offset_of!(JpegDecompressPublic, arith_code) == 320);

    // JFIF / Adobe marker fields — after the arith table arrays
    // (3 × 16 bytes = 48 bytes) and `restart_interval`.
    assert!(offset_of!(JpegDecompressPublic, restart_interval) > 320);
    assert!(offset_of!(JpegDecompressPublic, saw_JFIF_marker) > 320);
    assert!(offset_of!(JpegDecompressPublic, JFIF_major_version) > 320);
    assert!(offset_of!(JpegDecompressPublic, JFIF_minor_version) > 320);
    assert!(offset_of!(JpegDecompressPublic, density_unit) > 320);
    assert!(offset_of!(JpegDecompressPublic, X_density) > 320);
    assert!(offset_of!(JpegDecompressPublic, Y_density) > 320);
    assert!(offset_of!(JpegDecompressPublic, saw_Adobe_marker) > 320);
    assert!(offset_of!(JpegDecompressPublic, Adobe_transform) > 320);
};

// ===========================================================================
// FFI C2-{1..6}: classic libjpeg (`jpeg_*`) encode entry points.
// ===========================================================================
//
// This is the symmetric counterpart to the decode side above. The struct
// shape is a minimal subset of `jpeg_compress_struct` that covers the
// fields cjpeg / Pillow / ImageMagick actually read or write. Fields we
// don't expose are either computed internally (and reported back via
// `JpegCompressPublic`) or inert defaults.
//
// All entry points here must read from `references/libjpeg-turbo/src/
// jpeglib.h` for ABI-level signatures; we mirror them verbatim.

/// Verbatim `struct jpeg_destination_mgr` layout.
#[repr(C)]
pub struct JpegDestinationMgr {
    pub next_output_byte: *mut u8,
    pub free_in_buffer: usize,
    pub init_destination: Option<unsafe extern "C" fn(*mut c_void)>,
    pub empty_output_buffer: Option<unsafe extern "C" fn(*mut c_void) -> CBoolean>,
    pub term_destination: Option<unsafe extern "C" fn(*mut c_void)>,
}

// ---------------------------------------------------------------------------
// Sub-structs referenced by pointer from `struct jpeg_compress_struct`.
// We declare them `#[repr(C)]` with the libjpeg field order so callers that
// dereference the table pointers see the correct layout.
// ---------------------------------------------------------------------------

/// Mirrors `typedef struct { int comps_in_scan; int component_index[MAX_COMPS_IN_SCAN];
/// int Ss, Se; int Ah, Al; } jpeg_scan_info;`. `MAX_COMPS_IN_SCAN == 4` per `jpeglib.h`.
///
/// `JQuantTblPublic`, `JHuffTblPublic`, and `JpegComponentInfoPublic`
/// are defined once near the top of this file; the compress-side code
/// below references those canonical definitions.
#[repr(C)]
pub struct JpegScanInfoPublic {
    pub comps_in_scan: c_int,
    pub component_index: [c_int; 4],
    pub Ss: c_int,
    pub Se: c_int,
    pub Ah: c_int,
    pub Al: c_int,
}

/// Legacy alias used by the compress pipeline internals. Kept so that
/// existing compress helpers compile unchanged.
pub type JpegComponentInfoCompress = JpegComponentInfoPublic;

/// Byte-exact mirror of `struct jpeg_compress_struct` for
/// `JPEG_LIB_VERSION >= 80`. Field ordering, types, and padding all
/// match the libjpeg header verbatim so stock `cjpeg`, Pillow, and any
/// other consumer can link against our shim and read/write every field
/// at its real libjpeg offset.
///
/// We do NOT append a `priv_ptr` tail field past the libjpeg layout —
/// callers allocate the struct at its canonical size (584 bytes on
/// LP64) and writing beyond that would corrupt the caller's stack.
/// The `master: *mut jpeg_comp_master` slot (documented as opaque
/// libjpeg internal state; stock callers never dereference it) doubles
/// as the Rust-side private-state pointer.
#[repr(C)]
#[allow(non_snake_case)]
pub struct JpegCompressPublic {
    // --- jpeg_common_fields (offset 0..40) -------------------------------
    pub err: *mut JpegErrorMgr,
    pub mem: *mut c_void,
    pub progress: *mut c_void,
    pub client_data: *mut c_void,
    pub is_decompressor: CBoolean,
    pub global_state: c_int,
    // --- compressor-specific -------------------------------------------
    pub dest: *mut JpegDestinationMgr,
    // --- image description (offsets 48..64) ----------------------------
    pub image_width: JDimension,
    pub image_height: JDimension,
    pub input_components: c_int,
    pub in_color_space: c_int,
    // --- `double` forces 8-byte alignment; offset 64 ---------------------
    pub input_gamma: f64,
    // --- JPEG_LIB_VERSION >= 70: scale + jpeg_width/height -------------
    pub scale_num: c_uint,
    pub scale_denom: c_uint,
    pub jpeg_width: JDimension,
    pub jpeg_height: JDimension,
    // --- primary compression parameters --------------------------------
    pub data_precision: c_int,
    pub num_components: c_int,
    pub jpeg_color_space: c_int,
    pub comp_info: *mut JpegComponentInfoPublic,
    // --- quant / huff tables -------------------------------------------
    pub quant_tbl_ptrs: [*mut JQuantTblPublic; 4],
    // JPEG_LIB_VERSION >= 70
    pub q_scale_factor: [c_int; 4],
    pub dc_huff_tbl_ptrs: [*mut JHuffTblPublic; 4],
    pub ac_huff_tbl_ptrs: [*mut JHuffTblPublic; 4],
    // --- arith-coding tables -------------------------------------------
    pub arith_dc_L: [u8; 16],
    pub arith_dc_U: [u8; 16],
    pub arith_ac_K: [u8; 16],
    // --- scan scripting ------------------------------------------------
    pub num_scans: c_int,
    pub scan_info: *const JpegScanInfoPublic,
    // --- boolean compression options -----------------------------------
    pub raw_data_in: CBoolean,
    pub arith_code: CBoolean,
    pub optimize_coding: CBoolean,
    pub CCIR601_sampling: CBoolean,
    // JPEG_LIB_VERSION >= 70
    pub do_fancy_downsampling: CBoolean,
    pub smoothing_factor: c_int,
    pub dct_method: c_int,
    // --- restart marker control ---------------------------------------
    pub restart_interval: c_uint,
    pub restart_in_rows: c_int,
    // --- marker emission parameters -----------------------------------
    pub write_JFIF_header: CBoolean,
    pub JFIF_major_version: u8,
    pub JFIF_minor_version: u8,
    pub density_unit: u8,
    // Rust `#[repr(C)]` auto-inserts 1 byte of padding here so UINT16
    // `X_density` lands on its natural 2-byte boundary, matching the C
    // layout byte-for-byte.
    pub X_density: u16,
    pub Y_density: u16,
    // Rust `#[repr(C)]` auto-inserts 2 bytes of padding so
    // `write_Adobe_marker` (c_int, 4-byte aligned) lands at offset 336,
    // matching the C layout byte-for-byte.
    pub write_Adobe_marker: CBoolean,
    pub next_scanline: JDimension,
    // --- derived fields populated by `jpeg_start_compress` ------------
    pub progressive_mode: CBoolean,
    pub max_h_samp_factor: c_int,
    pub max_v_samp_factor: c_int,
    // JPEG_LIB_VERSION >= 70
    pub min_DCT_h_scaled_size: c_int,
    pub min_DCT_v_scaled_size: c_int,
    pub total_iMCU_rows: JDimension,
    // --- per-scan state ------------------------------------------------
    pub comps_in_scan: c_int,
    // Rust auto-pads 4 bytes so the pointer array lands on an 8-byte
    // boundary, matching the C layout.
    pub cur_comp_info: [*mut JpegComponentInfoPublic; 4],
    pub MCUs_per_row: JDimension,
    pub MCU_rows_in_scan: JDimension,
    pub blocks_in_MCU: c_int,
    pub MCU_membership: [c_int; 10],
    pub Ss: c_int,
    pub Se: c_int,
    pub Ah: c_int,
    pub Al: c_int,
    // --- JPEG_LIB_VERSION >= 80 extensions ----------------------------
    pub block_size: c_int,
    // Rust auto-pads 4 bytes so `natural_order` (pointer) lands on an
    // 8-byte boundary.
    pub natural_order: *const c_int,
    pub lim_Se: c_int,
    // Rust auto-pads 4 bytes so `master` (pointer) lands on an 8-byte
    // boundary.
    // --- opaque libjpeg-internal pointers ------------------------------
    // We repurpose `master` to hold our Rust-side private state.
    pub master: *mut c_void,
    pub main_ctrl: *mut c_void,
    pub prep: *mut c_void,
    pub coef: *mut c_void,
    pub marker: *mut c_void,
    pub cconvert: *mut c_void,
    pub downsample: *mut c_void,
    pub fdct: *mut c_void,
    pub entropy: *mut c_void,
    pub script_space: *mut JpegScanInfoPublic,
    pub script_space_size: c_int,
    // Rust auto-inserts 4 bytes of trailing padding so the struct's
    // total size (584 bytes) matches the canonical C layout on LP64.
}

// libjpeg compressor global_state values.
const CSTATE_START: c_int = 100;
#[allow(dead_code)]
const CSTATE_SCANNING: c_int = 101;
#[allow(dead_code)]
const CSTATE_RAW_OK: c_int = 102;
#[allow(dead_code)]
const CSTATE_WRCOEFS: c_int = 103;

/// `MAX_COMPONENTS` (`jmorecfg.h`): the entries of a compressor's `comp_info`
/// array, whatever the colour space (`jcparam.c:192-199`).
///
/// It says how much memory an application may write to, not how many components
/// an image can have here. That is [`MAX_COMPS_IN_SCAN`], see
/// [`refuse_component_count`]. The array once had room for that many entries,
/// and applications that write to all ten overran it (P4-364).
const MAX_COMPONENTS: usize = 10;

/// What an entry of a compressor's component array holds until a colour space
/// or the application gives it a component. C leaves its bytes undefined.
const UNUSED_COMPONENT: JpegComponentInfoPublic = JpegComponentInfoPublic {
    component_id: 0,
    component_index: 0,
    h_samp_factor: 0,
    v_samp_factor: 0,
    quant_tbl_no: 0,
    dc_tbl_no: 0,
    ac_tbl_no: 0,
    width_in_blocks: 0,
    height_in_blocks: 0,
    dct_h_scaled_size: DCTSIZE as c_int,
    dct_v_scaled_size: DCTSIZE as c_int,
    downsampled_width: 0,
    downsampled_height: 0,
    component_needed: 0,
    mcu_width: 0,
    mcu_height: 0,
    mcu_blocks: 0,
    mcu_sample_width: 0,
    last_col_width: 0,
    last_row_height: 0,
    quant_table: std::ptr::null_mut(),
    dct_table: std::ptr::null_mut(),
};

/// libjpeg's `OUTPUT_BUF_SIZE` (jdatadst.c:41). It is the stdio staging size
/// *and* the initial allocation `jpeg_mem_dest` makes when the caller supplies
/// no buffer, so the value is observable through `*outsize` and must match.
const OUTPUT_BUF_SIZE: usize = 4096;

/// Mirror of upstream `my_mem_destination_mgr` (jdatadst.c:46-54).
///
/// The ownership split is the whole point: `buffer` is whatever we are
/// currently filling — possibly memory the *application* owns — while
/// `newbuffer` is the only block this library ever allocated and therefore the
/// only one it may free. `bufsize` is a capacity, never a payload length.
struct MemDestState {
    outbuffer: *mut *mut u8,
    outsize: *mut std::os::raw::c_ulong,
    /// Library-allocated block, or null while the caller's buffer is in use.
    newbuffer: *mut u8,
    /// Start of the buffer currently being filled.
    buffer: *mut u8,
    /// Capacity of `buffer` in bytes.
    bufsize: usize,
}

/// Mirror of upstream `my_destination_mgr` (jdatadst.c:32-37).
struct StdioDestState {
    outfile: *mut c_void,
}

/// Destination variants, each carrying the private state its upstream
/// counterpart keeps behind the public `jpeg_destination_mgr`.
///
/// There is no "no destination" variant: that state is `dest_mgr: None`, since
/// a manager only ever exists because `jpeg_stdio_dest` or `jpeg_mem_dest`
/// created it with a concrete kind.
enum JpegDest {
    /// Application-owned `unsigned char **outbuffer` + `unsigned long *outsize`.
    Mem(MemDestState),
    /// `FILE *` written through `fwrite`, flushed by `term_destination`.
    File(StdioDestState),
}

/// Private encoder state held behind `JpegCompressPublic::priv_ptr`.
#[allow(dead_code)] // fields populated across C2-1..C2-5 subtasks
struct CompressPrivate {
    /// The library-provided destination manager, if one is installed, together
    /// with the private state its callbacks need. Deliberately *not* split
    /// into separate `CompressPrivate` fields — see `OwnedDestMgr`. Its
    /// [`PublishedBox::as_ptr`] is what `cinfo->dest` holds, and the library
    /// reaches the manager only through that pointer (P4-335).
    dest_mgr: Option<PublishedBox<OwnedDestMgr>>,
    /// Accumulated scanlines (8-bit depth). Laid out row-major
    /// `image_width * input_components` bytes per row.
    pixels_u8: Vec<u8>,
    /// Accumulated scanlines (12/16-bit depth). Laid out row-major as
    /// `image_width * input_components` u16 samples per row.
    pixels_u16: Vec<u16>,
    /// Data precision this buffer represents (8, 12, or 16).
    precision: u8,
    /// The component array this library allocated, if `cinfo->comp_info` was
    /// NULL when a colour space needed one. Like upstream's, which is in the
    /// permanent pool, it stays where it is until the compressor is destroyed.
    /// Nothing reads the components from here: `cinfo->comp_info` may be an
    /// array of the application's own.
    comp_info: Option<PublishedBox<[JpegComponentInfoPublic; MAX_COMPONENTS]>>,
    quality: u8,
    subsampling: libjpeg_turbo_rs::Subsampling,
    /// Lossless predictor (0 = lossy mode).
    lossless_predictor: u8,
    lossless_point_transform: u8,
    /// Application-supplied markers, accumulated during compression and
    /// emitted inside `jpeg_finish_compress` alongside the JPEG stream
    /// produced by the Rust encoder. Each `(marker_code, data)` tuple is
    /// inserted immediately after SOI. Data for `jpeg_write_m_byte` is
    /// streamed into the last entry.
    pending_markers: Vec<(c_int, Vec<u8>)>,
    /// ICC profile buffer (captured via `jpeg_write_icc_profile`).
    icc_profile: Option<Vec<u8>>,
    last_error: CString,
    /// If true, writer was started but has not produced output yet.
    have_started: bool,
    /// `jpeg_write_tables` mode: write only an abbreviated tables stream.
    tables_only: bool,
    /// Whether to write JFIF header (overrides C default of TRUE).
    write_jfif: bool,
    /// Suppress writing quant/huffman tables in this datastream.
    suppress_tables: bool,
    /// Custom quantization tables installed via `jpeg_add_quant_table`.
    /// Index = `which_tbl` (0..3). Each entry is 64 u16 values in
    /// natural order, matching upstream `JQUANT_TBL::quantval` and the native
    /// encoder input. Unused slots are `None`.
    quant_tables: Vec<Option<[u16; 64]>>,
    /// Coefficient handle stashed by `jpeg_write_coefficients`. The
    /// pointer is interpreted as `*const libjpeg_turbo_rs::JpegCoefficients`
    /// at finish time. Owned by the source `j_decompress_ptr`'s private
    /// state (see `jpeg_read_coefficients`); caller must keep that cinfo
    /// alive across the matching `jpeg_finish_compress` call.
    pending_coef_arrays: *const c_void,
    /// Per-component plane buffers accumulating caller-supplied raw
    /// (pre-downsampled) rows. Each `Vec<u8>` is sized
    /// `MCU-aligned_width × MCU-aligned_height` bytes for the component.
    /// Populated by `jpeg_write_raw_data` calls; consumed by
    /// `jpeg_finish_compress` via `libjpeg_turbo_rs::compress_raw`.
    raw_plane_buffers: Vec<Vec<u8>>,
    /// Number of rows already written into `raw_plane_buffers[i]` /
    /// `raw_plane_buffers_12[i]`. Reused across both 8-bit and 12-bit
    /// raw-data accumulators since the row-count semantics are
    /// identical (it counts logical rows, not bytes).
    raw_rows_filled: Vec<usize>,
    /// MCU-aligned width of each raw plane (samples per row).
    raw_plane_widths: Vec<usize>,
    /// MCU-aligned height of each raw plane (total rows in buffer).
    raw_plane_heights: Vec<usize>,
    /// 12-bit counterpart to `raw_plane_buffers`. Populated by
    /// `jpeg12_write_raw_data` (each i16 holds a 12-bit sample
    /// 0..4095); consumed by `jpeg_finish_compress` when
    /// `data_precision == 12` via `libjpeg_turbo_rs::compress_raw_12`.
    /// Empty when the 8-bit path is in use; non-empty otherwise.
    /// `raw_rows_filled` / `raw_plane_widths` / `raw_plane_heights` are
    /// shared with the 8-bit path — the 8-bit and 12-bit accumulators
    /// are mutually exclusive on a single cinfo (selected by
    /// `data_precision`).
    raw_plane_buffers_12: Vec<Vec<i16>>,
}

impl Default for CompressPrivate {
    fn default() -> Self {
        LIVE_COMPRESS_PRIVATE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            dest_mgr: None,
            pixels_u8: Vec::new(),
            pixels_u16: Vec::new(),
            precision: 8,
            comp_info: None,
            quality: 75,
            subsampling: libjpeg_turbo_rs::Subsampling::S420,
            lossless_predictor: 0,
            lossless_point_transform: 0,
            pending_markers: Vec::new(),
            icc_profile: None,
            last_error: CString::new("No error").expect("static"),
            have_started: false,
            tables_only: false,
            write_jfif: true,
            suppress_tables: false,
            quant_tables: Vec::new(),
            pending_coef_arrays: std::ptr::null(),
            raw_plane_buffers: Vec::new(),
            raw_rows_filled: Vec::new(),
            raw_plane_widths: Vec::new(),
            raw_plane_heights: Vec::new(),
            raw_plane_buffers_12: Vec::new(),
        }
    }
}

impl Drop for CompressPrivate {
    fn drop(&mut self) {
        LIVE_COMPRESS_PRIVATE.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// Helpers: reach into the caller's compress struct.
// ---------------------------------------------------------------------------

/// Interpret `cinfo` as our public compress struct. Returns `None` for NULL.
///
/// # Safety
/// Caller must guarantee that `cinfo` either is NULL or points to a
/// valid `JpegCompressPublic`-sized allocation.
unsafe fn cinfo_compress_mut<'a>(cinfo: *mut c_void) -> Option<&'a mut JpegCompressPublic> {
    if cinfo.is_null() {
        None
    } else {
        Some(unsafe { &mut *(cinfo as *mut JpegCompressPublic) })
    }
}

unsafe fn priv_compress_from_ptr<'a>(priv_ptr: *mut c_void) -> Option<&'a mut CompressPrivate> {
    if priv_ptr.is_null() {
        None
    } else {
        Some(unsafe { &mut *(priv_ptr as *mut CompressPrivate) })
    }
}

#[allow(dead_code)] // used in C2-2 (start_compress / write_scanlines)
fn jcs_to_pixel_format_for_input(cs: c_int) -> Option<PixelFormat> {
    // J_COLOR_SPACE values from libjpeg-turbo's `jmorecfg.h`. The
    // extended (`JCS_EXT_*`) family starts at 6 — Pillow's
    // `_imaging.so` resolves these names by enum, so honouring 6..15
    // is required for any classic-API caller built against
    // libjpeg-turbo. (An older mapping pinned them to 13..22 which
    // broke RGB encode for Pillow — see commit log.)
    match cs {
        JCS_GRAYSCALE => Some(PixelFormat::Grayscale),
        JCS_RGB => Some(PixelFormat::Rgb),
        JCS_YCBCR => Some(PixelFormat::Rgb), // treated as RGB during encode
        JCS_CMYK => Some(PixelFormat::Cmyk),
        // Extended color spaces (libjpeg-turbo only).
        6 /* JCS_EXT_RGB */ => Some(PixelFormat::Rgb),
        7 /* JCS_EXT_RGBX */ => Some(PixelFormat::Rgbx),
        8 /* JCS_EXT_BGR */ => Some(PixelFormat::Bgr),
        9 /* JCS_EXT_BGRX */ => Some(PixelFormat::Bgrx),
        10 /* JCS_EXT_XBGR */ => Some(PixelFormat::Xbgr),
        11 /* JCS_EXT_XRGB */ => Some(PixelFormat::Xrgb),
        12 /* JCS_EXT_RGBA */ => Some(PixelFormat::Rgba),
        13 /* JCS_EXT_BGRA */ => Some(PixelFormat::Bgra),
        14 /* JCS_EXT_ABGR */ => Some(PixelFormat::Abgr),
        15 /* JCS_EXT_ARGB */ => Some(PixelFormat::Argb),
        _ => None,
    }
}

fn default_num_components_for(cs: c_int) -> c_int {
    // Mirrors `jcs_to_pixel_format_for_input`; when the JCS_EXT
    // numbering moved to its canonical 6..15 range, this table moved
    // too.
    match cs {
        JCS_GRAYSCALE => 1,
        JCS_RGB | JCS_YCBCR => 3,
        JCS_CMYK | JCS_YCCK => 4,
        6 | 8 => 3,                               // JCS_EXT_RGB / JCS_EXT_BGR
        7 | 9 | 10 | 11 | 12 | 13 | 14 | 15 => 4, // _RGBX/BGRX/XBGR/XRGB/RGBA/BGRA/ABGR/ARGB
        _ => 3,
    }
}

// ---------------------------------------------------------------------------
// C2-1: jpeg_CreateCompress / destroy / stdio_dest / mem_dest / set_defaults
// / set_colorspace / default_colorspace / set_quality.
// ---------------------------------------------------------------------------

/// `jpeg_CreateCompress(cinfo, version, structsize)`.
///
/// The `jpeg_create_compress(cinfo)` macro expands to this function with
/// `version = JPEG_LIB_VERSION` and `structsize = sizeof(*cinfo)`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_CreateCompress(
    cinfo: *mut c_void,
    version: c_int,
    struct_size: usize,
) {
    crate::unwind_guard!((), {
        if cinfo.is_null() {
            return;
        }
        // P4-110, as in `jpeg_CreateDecompress`: validate before writing.
        if !create_abi_guards_pass(
            cinfo,
            version,
            struct_size,
            std::mem::size_of::<JpegCompressPublic>(),
            std::mem::offset_of!(JpegCompressPublic, mem),
        ) {
            return;
        }

        // As in `jpeg_CreateDecompress`: the guard established the caller's
        // object covers the whole mirror, but no `&mut` is formed over it —
        // `client_data` may be legitimately uninitialized under upstream's
        // preservation contract, so every default goes through a raw field
        // projection (P4-149).
        let p: *mut JpegCompressPublic = cinfo.cast();

        // `jcapimin.c` zeroes the struct and restores `err` and `client_data`.
        // This comment claimed that behaviour long before the code did it: the
        // writes below name most fields but not all, so a reused object kept
        // stale values in the remainder.
        // SAFETY: as in `jpeg_CreateDecompress` — exactly this many valid,
        // aligned bytes per the guards, plain-data fields, and neither
        // preserved slot read.
        unsafe {
            zero_public_struct_preserving_err_and_client_data(
                cinfo as *mut u8,
                std::mem::size_of::<JpegCompressPublic>(),
                std::mem::offset_of!(JpegCompressPublic, err),
                std::mem::offset_of!(JpegCompressPublic, client_data),
            );
        }

        // SAFETY: `p` covers the whole mirror per the create guards; each
        // write targets a distinct plain-data field through a raw projection,
        // so no reference over the struct (and its possibly-uninitialized
        // `client_data`) ever exists. Field set and values are unchanged from
        // the `&mut`-based version this replaced.
        unsafe {
            // Wire up the memory-manager vtable so stock cjpeg / jpegtran can
            // invoke `cinfo->mem->alloc_*` from their init paths.
            (&raw mut (*p).mem).write(memmgr::create_memory_mgr() as *mut c_void);
            (&raw mut (*p).progress).write(std::ptr::null_mut());
            (&raw mut (*p).is_decompressor).write(0);
            (&raw mut (*p).global_state).write(CSTATE_START);
            (&raw mut (*p).dest).write(std::ptr::null_mut());
            (&raw mut (*p).image_width).write(0);
            (&raw mut (*p).image_height).write(0);
            (&raw mut (*p).input_components).write(0);
            (&raw mut (*p).in_color_space).write(JCS_UNKNOWN);
            (&raw mut (*p).input_gamma).write(1.0);
            (&raw mut (*p).scale_num).write(1);
            (&raw mut (*p).scale_denom).write(1);
            (&raw mut (*p).jpeg_width).write(0);
            (&raw mut (*p).jpeg_height).write(0);
            (&raw mut (*p).data_precision).write(8); // BITS_IN_JSAMPLE
            (&raw mut (*p).num_components).write(0);
            (&raw mut (*p).jpeg_color_space).write(JCS_UNKNOWN);
            (&raw mut (*p).comp_info).write(std::ptr::null_mut());
            (&raw mut (*p).quant_tbl_ptrs).write([std::ptr::null_mut(); 4]);
            (&raw mut (*p).q_scale_factor).write([100; 4]);
            (&raw mut (*p).dc_huff_tbl_ptrs).write([std::ptr::null_mut(); 4]);
            (&raw mut (*p).ac_huff_tbl_ptrs).write([std::ptr::null_mut(); 4]);
            (&raw mut (*p).arith_dc_L).write([0; 16]);
            (&raw mut (*p).arith_dc_U).write([0; 16]);
            (&raw mut (*p).arith_ac_K).write([0; 16]);
            (&raw mut (*p).num_scans).write(0);
            (&raw mut (*p).scan_info).write(std::ptr::null());
            (&raw mut (*p).raw_data_in).write(0);
            (&raw mut (*p).arith_code).write(0);
            (&raw mut (*p).optimize_coding).write(0);
            (&raw mut (*p).CCIR601_sampling).write(0);
            (&raw mut (*p).do_fancy_downsampling).write(0);
            (&raw mut (*p).smoothing_factor).write(0);
            (&raw mut (*p).dct_method).write(0); // JDCT_ISLOW
            (&raw mut (*p).restart_interval).write(0);
            (&raw mut (*p).restart_in_rows).write(0);
            (&raw mut (*p).write_JFIF_header).write(1);
            (&raw mut (*p).JFIF_major_version).write(1);
            (&raw mut (*p).JFIF_minor_version).write(1);
            (&raw mut (*p).density_unit).write(0);
            (&raw mut (*p).X_density).write(1);
            (&raw mut (*p).Y_density).write(1);
            (&raw mut (*p).write_Adobe_marker).write(0);
            (&raw mut (*p).next_scanline).write(0);
            (&raw mut (*p).progressive_mode).write(0);
            (&raw mut (*p).max_h_samp_factor).write(0);
            (&raw mut (*p).max_v_samp_factor).write(0);
            (&raw mut (*p).min_DCT_h_scaled_size).write(8); // DCTSIZE
            (&raw mut (*p).min_DCT_v_scaled_size).write(8);
            (&raw mut (*p).total_iMCU_rows).write(0);
            (&raw mut (*p).comps_in_scan).write(0);
            (&raw mut (*p).cur_comp_info).write([std::ptr::null_mut(); 4]);
            (&raw mut (*p).MCUs_per_row).write(0);
            (&raw mut (*p).MCU_rows_in_scan).write(0);
            (&raw mut (*p).blocks_in_MCU).write(0);
            (&raw mut (*p).MCU_membership).write([0; 10]);
            (&raw mut (*p).Ss).write(0);
            (&raw mut (*p).Se).write(0);
            (&raw mut (*p).Ah).write(0);
            (&raw mut (*p).Al).write(0);
            (&raw mut (*p).block_size).write(8); // DCTSIZE (JPEG_LIB_VERSION >= 80)
            (&raw mut (*p).natural_order).write(std::ptr::null());
            (&raw mut (*p).lim_Se).write(63); // DCTSIZE2 - 1

            // `master` doubles as our Rust-side private-state pointer;
            // everything else in the tail is opaque libjpeg internal state we
            // never populate.
            (&raw mut (*p).main_ctrl).write(std::ptr::null_mut());
            (&raw mut (*p).prep).write(std::ptr::null_mut());
            (&raw mut (*p).coef).write(std::ptr::null_mut());
            (&raw mut (*p).marker).write(std::ptr::null_mut());
            (&raw mut (*p).cconvert).write(std::ptr::null_mut());
            (&raw mut (*p).downsample).write(std::ptr::null_mut());
            (&raw mut (*p).fdct).write(std::ptr::null_mut());
            (&raw mut (*p).entropy).write(std::ptr::null_mut());
            (&raw mut (*p).script_space).write(std::ptr::null_mut());
            (&raw mut (*p).script_space_size).write(0);

            let private: Box<CompressPrivate> = Box::default();
            (&raw mut (*p).master).write(Box::into_raw(private) as *mut c_void);
        }
    })
}

/// Expansion of the `jpeg_create_compress(cinfo)` convenience macro.
/// libjpeg emits a direct call to `jpeg_CreateCompress` — we provide
/// both names so callers compiled against either form link cleanly.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_create_compress(cinfo: *mut c_void) {
    crate::unwind_guard!((), {
        unsafe { jpeg_CreateCompress(cinfo, 80, std::mem::size_of::<JpegCompressPublic>()) };
    })
}

fn calc_compress_jpeg_dimensions(c: &mut JpegCompressPublic, lossless: bool) {
    c.jpeg_width = c.image_width;
    c.jpeg_height = c.image_height;
    let data_unit: c_int = if lossless { 1 } else { DCTSIZE as c_int };
    c.min_DCT_h_scaled_size = data_unit;
    c.min_DCT_v_scaled_size = data_unit;
}

/// `jpeg_calc_jpeg_dimensions(cinfo)`.
///
/// Mirrors libjpeg-turbo's no-compression-scaling build: JPEG image
/// dimensions are hardwired to the input image dimensions, and the scaled
/// DCT unit is 8 for lossy JPEG or 1 for lossless JPEG.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_calc_jpeg_dimensions(cinfo: *mut c_void) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let lossless: bool = match unsafe { priv_compress_from_ptr(c.master) } {
            Some(p) => p.lossless_predictor != 0,
            None => false,
        };
        calc_compress_jpeg_dimensions(c, lossless);
    })
}

/// `jpeg_destroy_compress(cinfo)`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_destroy_compress(cinfo: *mut c_void) {
    crate::unwind_guard!((), {
        // Nothing was ever created here — or it was already destroyed. Reading
        // `master` out of such an object and handing it to `Box::from_raw`
        // freed whatever bit pattern the caller's allocation happened to hold;
        // with the P4-110 guards in place that is reached routinely, because a
        // rejected create leaves the object untouched and callers still call
        // destroy. Upstream gates its whole teardown on this field for the
        // same reason.
        if common_mem_is_null(cinfo, std::mem::offset_of!(JpegCompressPublic, mem)) {
            return;
        }
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        if !c.master.is_null() {
            // SAFETY: we allocated this in `jpeg_CreateCompress`.
            let _drop: Box<CompressPrivate> =
                unsafe { Box::from_raw(c.master as *mut CompressPrivate) };
            c.master = std::ptr::null_mut();
        }
        // Release the memory manager and every pool it owns; mirrors
        // `self_destruct` in jmemmgr.c.
        if !c.mem.is_null() {
            // SAFETY: `c.mem` was produced by `memmgr::create_memory_mgr`
            // in `jpeg_CreateCompress` and has not been freed.
            unsafe {
                memmgr::destroy_memory_mgr(c.mem as *mut memmgr::JpegMemoryMgr);
            }
            c.mem = std::ptr::null_mut();
        }
        c.dest = std::ptr::null_mut();
        c.comp_info = std::ptr::null_mut();
        c.global_state = 0;
    })
}

// --- destination manager callbacks -------------------------------------
//
// Two independent callback sets, exactly as upstream jdatadst.c has them, and
// — more importantly — the private state each one needs lives *inside the
// manager*, reachable only through `cinfo->dest`. Upstream does the same:
// `my_mem_destination_mgr` embeds the public `jpeg_destination_mgr` as its
// first member and every callback recovers itself with
// `(my_mem_dest_ptr)cinfo->dest` (jdatadst.c:46-56, 128).
//
// Keeping it there rather than in `CompressPrivate` is a soundness
// requirement, not a stylistic echo. The callbacks run underneath a Rust frame
// that already holds `&mut CompressPrivate`; if a callback re-derived a second
// `&mut CompressPrivate` from `cinfo->master` it would be a sibling of that
// live reference, not a reborrow of it, invalidating the caller's tag and
// making every post-flush read of this state undefined behaviour that LLVM's
// `noalias` is entitled to fold away.

/// Our destination manager plus the private state its callbacks need.
///
/// `pub_mgr` **must** stay the first field: `cinfo->dest` holds this whole
/// struct's pointer cast to its first field, and the callbacks cast straight
/// back, mirroring upstream's `struct jpeg_destination_mgr pub` first member
/// (jdatadst.c:33, 47). Because the published pointer is the whole struct's
/// (`install_dest_mgr`), that cast stays inside its provenance (P4-335).
#[repr(C)]
struct OwnedDestMgr {
    pub_mgr: JpegDestinationMgr,
    kind: JpegDest,
    /// stdio staging block; upstream's `JPOOL_IMAGE` `OUTPUT_BUF_SIZE` buffer
    /// (jdatadst.c:70-72). The memory destination never uses it — like
    /// upstream it fills the caller's buffer directly.
    staging: Vec<u8>,
    /// A failure detected inside a callback, as an upstream `JERR_*` code.
    ///
    /// Upstream raises these with `ERREXIT` from inside the callback, which
    /// `longjmp`s straight out. We cannot: the callbacks run underneath a Rust
    /// frame that still owns the encoded `Vec`, and a `longjmp` past it would
    /// leak the allocation with no owner left to free it. So the callback
    /// records the code, byte emission stops, and the public entry point
    /// raises it through `error_exit` once its own allocations are dropped.
    /// The C-visible behaviour is identical — `jpeg_finish_compress` still
    /// leaves through `error_exit` with the same `msg_code`.
    /// `(code, msg_parm.i[0])` — the parm carries upstream's `ERREXIT1`
    /// payload where one exists (`jdatadst.c`'s growth failure is case 12,
    /// its overflow guard case 13).
    pending_error: Option<(c_int, Option<c_int>)>,
}

impl OwnedDestMgr {
    fn new(
        kind: JpegDest,
        init_destination: unsafe extern "C" fn(*mut c_void),
        empty_output_buffer: unsafe extern "C" fn(*mut c_void) -> CBoolean,
        term_destination: unsafe extern "C" fn(*mut c_void),
    ) -> Self {
        Self {
            pub_mgr: JpegDestinationMgr {
                next_output_byte: std::ptr::null_mut(),
                free_in_buffer: 0,
                init_destination: Some(init_destination),
                empty_output_buffer: Some(empty_output_buffer),
                term_destination: Some(term_destination),
            },
            kind,
            staging: Vec::new(),
            pending_error: None,
        }
    }
}

/// Recover our `OwnedDestMgr` from `cinfo` inside one of our own callbacks.
///
/// # Safety
///
/// Only valid from a callback this module installed. Reaching such a callback
/// means `cinfo->dest` is the pointer to an `OwnedDestMgr` we own, cast to its
/// first field `pub_mgr` — a caller cannot invoke it through a foreign manager
/// without having first copied our function pointers into it, which no libjpeg
/// contract permits.
unsafe fn owned_dest_mut<'a>(cinfo: *mut c_void) -> Option<&'a mut OwnedDestMgr> {
    let c: &mut JpegCompressPublic = unsafe { cinfo_compress_mut(cinfo) }?;
    let dest: *mut JpegDestinationMgr = c.dest;
    if dest.is_null() {
        return None;
    }
    // SAFETY: `pub_mgr` is the first field of a `#[repr(C)]` struct, so the
    // manager pointer and the owning struct share an address, and
    // `install_dest_mgr` publishes the whole manager's `PublishedBox` pointer,
    // so `dest` carries the provenance of every field, not only `pub_mgr`.
    Some(unsafe { &mut *(dest as *mut OwnedDestMgr) })
}

/// Upstream `init_mem_destination` (jdatadst.c:78-82): deliberately empty.
/// `jpeg_mem_dest` has already published `next_output_byte` / `free_in_buffer`,
/// and re-initialising here would discard bytes on a buffered-image restart.
unsafe extern "C" fn mem_init_destination(_cinfo: *mut c_void) {}

/// Upstream `empty_mem_output_buffer` (jdatadst.c:123-161): the current buffer
/// is full, so allocate a double-sized replacement, copy everything written so
/// far into it, and free *only* a block we allocated ourselves.
unsafe extern "C" fn mem_empty_output_buffer(cinfo: *mut c_void) -> CBoolean {
    let owned: &mut OwnedDestMgr = match unsafe { owned_dest_mut(cinfo) } {
        Some(o) => o,
        None => return 0,
    };
    let state: &mut MemDestState = match owned.kind {
        JpegDest::Mem(ref mut s) => s,
        // Unreachable through libjpeg's own flow: this callback is only
        // installed by `jpeg_mem_dest`, which always sets a `Mem` kind. Report
        // it as a buffer problem rather than letting it read as suspension.
        JpegDest::File(_) => {
            owned.pending_error = Some((JERR_BUFFER_SIZE, None));
            return 0;
        }
    };
    if state.buffer.is_null() {
        owned.pending_error = Some((JERR_BUFFER_SIZE, None));
        return 0;
    }

    // Exact doubling, as upstream (jdatadst.c:142). `bufsize` is never 0 here:
    // `jpeg_mem_dest` replaces a zero-capacity caller buffer with its own
    // `OUTPUT_BUF_SIZE` allocation, so this cannot degenerate to `malloc(0)`.
    let old_bufsize: usize = state.bufsize;
    // `checked_mul`, not saturating: an overflow here must not turn into
    // `usize::MAX`, which is the worst value to hand an allocator. Upstream
    // guards the same doubling with `bufsize > SIZE_MAX / 2` and reports it as
    // `JERR_OUT_OF_MEMORY` case 13 (jdatadst.c:140-141, new in 3.2.0), so the
    // overflow arm carries that case rather than the allocation failure's.
    // Either way the size is never a wrapped or saturated lie (P4-139
    // criterion 3).
    let nextsize: usize = match old_bufsize.checked_mul(2) {
        Some(n) => n,
        None => {
            owned.pending_error =
                Some((JERR_OUT_OF_MEMORY, Some(OOM_CASE_MEM_DEST_GROWTH_OVERFLOW)));
            return 0;
        }
    };
    let nextbuffer: *mut u8 = crate::alloc::libc_malloc(nextsize);
    if nextbuffer.is_null() {
        // Upstream: ERREXIT1(cinfo, JERR_OUT_OF_MEMORY, 12) (jdatadst.c:146).
        owned.pending_error = Some((JERR_OUT_OF_MEMORY, Some(OOM_CASE_MEM_DEST_GROWTH)));
        return 0;
    }
    // SAFETY: `state.buffer` is a live `old_bufsize`-byte block (either the
    // caller's buffer, whose capacity they declared, or our own allocation),
    // and `nextbuffer` is a fresh block strictly larger than `old_bufsize`.
    unsafe {
        std::ptr::copy_nonoverlapping(state.buffer, nextbuffer, old_bufsize);
    }
    // Only ever free memory this library allocated. A caller-supplied buffer
    // stays caller-owned (jdatadst.c:245-247) — freeing it would be a
    // free-of-stack/static or a double free once the caller frees it too.
    if !state.newbuffer.is_null() {
        crate::alloc::libc_free(state.newbuffer);
    }
    state.newbuffer = nextbuffer;
    state.buffer = nextbuffer;
    state.bufsize = nextsize;
    // SAFETY: `nextbuffer` has `nextsize == 2 * old_bufsize` bytes, so the
    // offset is in bounds and `old_bufsize` bytes remain writable after it.
    owned.pub_mgr.next_output_byte = unsafe { nextbuffer.add(old_bufsize) };
    owned.pub_mgr.free_in_buffer = old_bufsize;
    1
}

/// Upstream `term_mem_destination` (jdatadst.c:190-197): publish the buffer
/// actually in use and the number of bytes written into it.
unsafe extern "C" fn mem_term_destination(cinfo: *mut c_void) {
    let owned: &mut OwnedDestMgr = match unsafe { owned_dest_mut(cinfo) } {
        Some(o) => o,
        None => return,
    };
    // Upstream subtracts in `size_t` and would wrap; we clamp instead. Only an
    // application that corrupted `free_in_buffer` past `bufsize` can tell the
    // difference, and reporting 0 beats reporting a near-`SIZE_MAX` length.
    let free_in_buffer: usize = owned.pub_mgr.free_in_buffer;
    if let JpegDest::Mem(ref state) = owned.kind {
        // SAFETY: both out-pointers were validated non-NULL in `jpeg_mem_dest`
        // and belong to the caller for the lifetime of this compress handle.
        unsafe {
            *state.outbuffer = state.buffer;
            *state.outsize = state.bufsize.saturating_sub(free_in_buffer) as std::os::raw::c_ulong;
        }
    }
}

/// Upstream `init_destination` (jdatadst.c:64-76): hand the compressor an
/// `OUTPUT_BUF_SIZE` staging block to fill.
unsafe extern "C" fn stdio_init_destination(cinfo: *mut c_void) {
    let owned: &mut OwnedDestMgr = match unsafe { owned_dest_mut(cinfo) } {
        Some(o) => o,
        None => return,
    };
    owned.staging.clear();
    owned.staging.resize(OUTPUT_BUF_SIZE, 0);
    owned.pub_mgr.next_output_byte = owned.staging.as_mut_ptr();
    owned.pub_mgr.free_in_buffer = OUTPUT_BUF_SIZE;
}

/// Upstream `empty_output_buffer` (jdatadst.c:108-121): write the staging
/// block out and reset it. A short write is `JERR_FILE_WRITE`.
unsafe extern "C" fn stdio_empty_output_buffer(cinfo: *mut c_void) -> CBoolean {
    let owned: &mut OwnedDestMgr = match unsafe { owned_dest_mut(cinfo) } {
        Some(o) => o,
        None => return 0,
    };
    let file: *mut c_void = match owned.kind {
        JpegDest::File(ref s) => s.outfile,
        // See `mem_empty_output_buffer`: not reachable through libjpeg's flow.
        JpegDest::Mem(_) => {
            owned.pending_error = Some((JERR_BUFFER_SIZE, None));
            return 0;
        }
    };
    if file.is_null() {
        owned.pending_error = Some((JERR_FILE_WRITE, None));
        return 0;
    }
    // Upstream writes a hard-coded OUTPUT_BUF_SIZE because it only ever calls
    // this callback with a full buffer. Deriving the count from
    // `free_in_buffer` is identical in that case and avoids emitting
    // uninitialised staging bytes if anything ever calls it early.
    let datacount: usize = owned
        .staging
        .len()
        .saturating_sub(owned.pub_mgr.free_in_buffer);
    if datacount > 0 && write_c_file(file, &owned.staging[..datacount]) != datacount {
        owned.pending_error = Some((JERR_FILE_WRITE, None));
        return 0;
    }
    owned.pub_mgr.next_output_byte = owned.staging.as_mut_ptr();
    owned.pub_mgr.free_in_buffer = owned.staging.len();
    1
}

/// Upstream `term_destination` (jdatadst.c:173-188): flush the tail, `fflush`,
/// and fail on any `ferror` the stream accumulated.
unsafe extern "C" fn stdio_term_destination(cinfo: *mut c_void) {
    let owned: &mut OwnedDestMgr = match unsafe { owned_dest_mut(cinfo) } {
        Some(o) => o,
        None => return,
    };
    let file: *mut c_void = match owned.kind {
        JpegDest::File(ref s) => s.outfile,
        JpegDest::Mem(_) => {
            owned.pending_error = Some((JERR_BUFFER_SIZE, None));
            return;
        }
    };
    if file.is_null() {
        owned.pending_error = Some((JERR_FILE_WRITE, None));
        return;
    }
    let datacount: usize = owned
        .staging
        .len()
        .saturating_sub(owned.pub_mgr.free_in_buffer);
    if datacount > 0 && write_c_file(file, &owned.staging[..datacount]) != datacount {
        owned.pending_error = Some((JERR_FILE_WRITE, None));
        return;
    }
    // SAFETY: `file` is the caller-supplied `FILE *`, still open per the
    // libjpeg contract that the application closes it after compression.
    unsafe {
        c_fflush(file);
        if c_ferror(file) != 0 {
            owned.pending_error = Some((JERR_FILE_WRITE, None));
        }
    }
}

extern "C" {
    #[link_name = "fwrite"]
    fn c_fwrite(ptr: *const c_void, size: usize, nmemb: usize, stream: *mut c_void) -> usize;
    #[link_name = "fflush"]
    fn c_fflush(stream: *mut c_void) -> c_int;
    #[link_name = "ferror"]
    fn c_ferror(stream: *mut c_void) -> c_int;
}

/// Write `bytes` to a `FILE *` via libc `fwrite`, returning the byte count it
/// accepted so callers can detect a short write.
fn write_c_file(file: *mut c_void, bytes: &[u8]) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    // SAFETY: `file` is a caller-supplied `FILE *` and `bytes` is a live slice.
    unsafe { c_fwrite(bytes.as_ptr() as *const c_void, 1, bytes.len(), file) }
}

/// Whether `cinfo->dest` is the manager this module installed.
fn dest_mgr_is_ours(c: &JpegCompressPublic, priv_state: &CompressPrivate) -> bool {
    // An address comparison only: `pub_mgr` is the first field of the
    // `#[repr(C)]` manager, so the two share an address.
    priv_state
        .dest_mgr
        .as_ref()
        .is_some_and(|mgr: &PublishedBox<OwnedDestMgr>| {
            std::ptr::eq(
                c.dest as *const JpegDestinationMgr,
                mgr.as_ptr() as *const JpegDestinationMgr,
            )
        })
}

/// Reject reusing a destination manager this function did not create.
///
/// Upstream (jdatadst.c:218-226 / 266-271) compares `init_destination` against
/// its own callback: the manager's private area behind the public struct may be
/// a different size, so reinterpreting a foreign one would read and write out
/// of bounds. We compare the manager's *address* against our own box and check
/// the recorded kind, which decides the same question without depending on
/// function-pointer identity surviving linker identical-code folding.
///
/// Returns `true` when the caller may proceed. On `false` the caller raises
/// `JERR_BUFFER_SIZE` itself, once this call has returned: `c` and
/// `priv_state` are reference arguments, protected for the whole call, and an
/// `error_exit` that destroys the compressor writes `cinfo` and frees the
/// private state under them (P4-302).
fn dest_mgr_is_reusable(
    c: &JpegCompressPublic,
    priv_state: &CompressPrivate,
    want_mem: bool,
) -> bool {
    if c.dest.is_null() {
        return true;
    }
    dest_mgr_is_ours(c, priv_state)
        && priv_state
            .dest_mgr
            .as_ref()
            .is_some_and(|mgr: &PublishedBox<OwnedDestMgr>| {
                let mgr: *const OwnedDestMgr = mgr.as_ptr();
                // SAFETY: the live published manager; a shared borrow of the
                // one field, ended before this returns.
                let is_mem: bool = unsafe { matches!(&(*mgr).kind, JpegDest::Mem(_)) };
                is_mem == want_mem
            })
}

/// Install a destination manager that streams bytes into a `FILE *`.
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `outfile` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
///
/// `outfile` is **retained**: the `FILE *` is stored on `cinfo` and written
/// during later calls, so it must stay open until the destination is
/// replaced or the `cinfo` is finished, aborted, or destroyed — see
/// [Retained pointers](crate#pointer-contract).
#[no_mangle]
pub unsafe extern "C" fn jpeg_stdio_dest(cinfo: *mut c_void, outfile: *mut c_void) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        if !dest_mgr_is_reusable(c, priv_state, /*want_mem=*/ false) {
            invoke_error_exit(cinfo, JERR_BUFFER_SIZE);
            return;
        }
        install_dest_mgr(
            c,
            priv_state,
            JpegDest::File(StdioDestState { outfile }),
            stdio_init_destination,
            stdio_empty_output_buffer,
            stdio_term_destination,
        );
    })
}

/// Install a destination manager that fills the caller's buffer, growing into
/// library-allocated memory only when the caller's capacity runs out.
///
/// Mirrors upstream `jpeg_mem_dest` (jdatadst.c:250-291) including its
/// ownership rule: `*outsize` is the caller buffer's **capacity**, and a
/// caller-supplied buffer is never freed by this library.
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `outbuffer`, `outsize` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
///
/// `outbuffer`/`outsize` are **retained**: this function stores them on
/// `cinfo` and writes through them during later calls, so they must stay
/// valid and unmoved until the destination is replaced or the `cinfo` is
/// finished, aborted, or destroyed — see
/// [Retained pointers](crate#pointer-contract).
#[no_mangle]
pub unsafe extern "C" fn jpeg_mem_dest(
    cinfo: *mut c_void,
    outbuffer: *mut *mut u8,
    outsize: *mut std::os::raw::c_ulong,
) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        if outbuffer.is_null() || outsize.is_null() {
            // Upstream: ERREXIT(cinfo, JERR_BUFFER_SIZE) (jdatadst.c:256-257).
            invoke_error_exit(cinfo, JERR_BUFFER_SIZE);
            return;
        }
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        if !dest_mgr_is_reusable(c, priv_state, /*want_mem=*/ true) {
            invoke_error_exit(cinfo, JERR_BUFFER_SIZE);
            return;
        }

        // SAFETY: both pointers are non-null caller storage, checked above.
        let (caller_buffer, caller_capacity): (*mut u8, usize) =
            unsafe { (*outbuffer, *outsize as usize) };
        let mut state: MemDestState = MemDestState {
            outbuffer,
            outsize,
            newbuffer: std::ptr::null_mut(),
            buffer: caller_buffer,
            bufsize: caller_capacity,
        };
        if caller_buffer.is_null() || caller_capacity == 0 {
            // No usable caller buffer: allocate one and publish it right away,
            // exactly as upstream does (jdatadst.c:281-287). Consumers such as
            // libtiff read `*outbuffer` before any compression happens.
            let fresh: *mut u8 = crate::alloc::libc_malloc(OUTPUT_BUF_SIZE);
            if fresh.is_null() {
                invoke_error_exit_parm(cinfo, JERR_OUT_OF_MEMORY, OOM_CASE_MEM_DEST_INITIAL);
                return;
            }
            state.newbuffer = fresh;
            state.buffer = fresh;
            state.bufsize = OUTPUT_BUF_SIZE;
            // SAFETY: caller storage, validated non-null above.
            unsafe {
                *outbuffer = fresh;
                *outsize = OUTPUT_BUF_SIZE as std::os::raw::c_ulong;
            }
        }

        let buffer: *mut u8 = state.buffer;
        let bufsize: usize = state.bufsize;
        install_dest_mgr(
            c,
            priv_state,
            JpegDest::Mem(state),
            mem_init_destination,
            mem_empty_output_buffer,
            mem_term_destination,
        );
        // Upstream publishes the write cursor from `jpeg_mem_dest` itself, not
        // from `init_destination` (jdatadst.c:289-290). Written through the
        // pointer `install_dest_mgr` just published, so that pointer, and any
        // copy of it a caller takes, stays usable (P4-335).
        let dest: *mut JpegDestinationMgr = c.dest;
        if !dest.is_null() {
            // SAFETY: `dest` is the live manager `install_dest_mgr` published.
            unsafe {
                (*dest).next_output_byte = buffer;
                (*dest).free_in_buffer = bufsize;
            }
        }
    })
}

/// Create-or-reuse the `OwnedDestMgr` and set `cinfo.dest` to the whole
/// manager's pointer, cast to its public part.
///
/// Upstream keeps the manager in the permanent pool so it survives
/// `jpeg_abort` and multi-image reuse; our equivalent is the box owned by
/// `CompressPrivate`, which lives until `jpeg_destroy_compress`.
fn install_dest_mgr(
    c: &mut JpegCompressPublic,
    priv_state: &mut CompressPrivate,
    kind: JpegDest,
    init_destination: unsafe extern "C" fn(*mut c_void),
    empty_output_buffer: unsafe extern "C" fn(*mut c_void) -> CBoolean,
    term_destination: unsafe extern "C" fn(*mut c_void),
) {
    let mgr: *mut OwnedDestMgr = match priv_state.dest_mgr.as_ref() {
        Some(existing) => {
            let mgr: *mut OwnedDestMgr = existing.as_ptr();
            // SAFETY: the live manager this object published; rewritten in
            // place through that same pointer, as upstream's second
            // `jpeg_mem_dest` / `jpeg_stdio_dest` rewrites its permanent
            // manager, so a copy of `cinfo->dest` a caller holds stays usable
            // (P4-335). No destination callback is running.
            unsafe {
                (*mgr).pub_mgr.init_destination = Some(init_destination);
                (*mgr).pub_mgr.empty_output_buffer = Some(empty_output_buffer);
                (*mgr).pub_mgr.term_destination = Some(term_destination);
                (*mgr).kind = kind;
                (*mgr).pending_error = None;
            }
            mgr
        }
        None => priv_state
            .dest_mgr
            .insert(PublishedBox::new(OwnedDestMgr::new(
                kind,
                init_destination,
                empty_output_buffer,
                term_destination,
            )))
            .as_ptr(),
    };
    // The whole manager's pointer, cast to its first field: the callbacks cast
    // `cinfo->dest` back to `OwnedDestMgr`, so it must carry the whole
    // allocation, not only `pub_mgr`.
    c.dest = mgr.cast::<JpegDestinationMgr>();
}

/// Give the first `num_components` entries of `comp_info[]` the defaults of the
/// current `jpeg_color_space`, as `jcparam.c`'s `SET_COMP` does. The entries
/// behind them keep what they hold.
///
/// The caller has set `num_components` to at most [`MAX_COMPONENTS`].
fn apply_colorspace_defaults(c: &mut JpegCompressPublic, priv_state: &mut CompressPrivate) {
    // Only an array that is not there is allocated (jcparam.c:195). An
    // application may bring its own before `jpeg_set_defaults`.
    if c.comp_info.is_null() {
        c.comp_info = priv_state
            .comp_info
            .get_or_insert_with(|| PublishedBox::new([UNUSED_COMPONENT; MAX_COMPONENTS]))
            .as_ptr()
            .cast::<JpegComponentInfoPublic>();
    }
    for i in 0..c.num_components as usize {
        // ID assignments follow libjpeg: 1..N for YCbCr/CMYK/RGB,
        // 'R','G','B' (= 82,71,66) for explicit JCS_RGB (libjpeg-turbo
        // accepts either, but matches the common `1..N` form here).
        let id: c_int = match c.jpeg_color_space {
            JCS_GRAYSCALE => 1,
            JCS_YCBCR | JCS_YCCK => (i + 1) as c_int,
            JCS_RGB => match i {
                0 => 82,
                1 => 71,
                2 => 66,
                _ => (i + 1) as c_int,
            },
            JCS_CMYK => (i + 1) as c_int,
            JCS_UNKNOWN => i as c_int,
            _ => (i + 1) as c_int,
        };
        let (h, v): (c_int, c_int) = match (c.jpeg_color_space, i) {
            (JCS_YCBCR, 0) | (JCS_YCCK, 0) => (2, 2),
            // Luma component gets 2x2 by default (4:2:0 subsampling).
            _ => (1, 1),
        };
        // Chroma and K channels share quant/Huffman table 1.
        let (qt, dc, ac): (c_int, c_int, c_int) = match (c.jpeg_color_space, i) {
            (JCS_YCBCR, 0) | (JCS_YCCK, 0) | (JCS_YCCK, 3) => (0, 0, 0),
            (JCS_YCBCR, _) | (JCS_YCCK, _) => (1, 1, 1),
            _ => (0, 0, 0),
        };
        // SAFETY: `i < num_components <= MAX_COMPONENTS`, which is the length
        // of the array above. An application's own array has at least
        // `num_components` entries; upstream writes to the same ones.
        unsafe {
            let component: *mut JpegComponentInfoPublic = c.comp_info.add(i);
            (*component).component_id = id;
            (*component).component_index = i as c_int;
            (*component).h_samp_factor = h;
            (*component).v_samp_factor = v;
            (*component).quant_tbl_no = qt;
            (*component).dc_tbl_no = dc;
            (*component).ac_tbl_no = ac;
        }
    }
}

/// `jpeg_default_colorspace(cinfo)` — pick the standard JPEG color space
/// corresponding to `in_color_space`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_default_colorspace(cinfo: *mut c_void) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        // JCS_EXT_* values follow libjpeg-turbo `jmorecfg.h` enum order
        // (`JCS_EXT_RGB = 6` … `JCS_EXT_ARGB = 15`). All RGB-family
        // packed inputs map to a YCbCr-encoded JPEG datastream.
        let jcs: c_int = match c.in_color_space {
            JCS_GRAYSCALE => JCS_GRAYSCALE,
            JCS_RGB => JCS_YCBCR,
            JCS_YCBCR => JCS_YCBCR,
            JCS_CMYK => JCS_CMYK,
            JCS_YCCK => JCS_YCCK,
            6..=15 => JCS_YCBCR,
            _ => JCS_UNKNOWN,
        };
        unsafe { jpeg_set_colorspace(cinfo, jcs) };
    })
}

/// `jpeg_set_colorspace(cinfo, colorspace)` — select the JPEG color space
/// and populate `comp_info[]` with libjpeg's defaults.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_set_colorspace(cinfo: *mut c_void, colorspace: c_int) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        c.jpeg_color_space = colorspace;
        c.num_components = if colorspace == JCS_UNKNOWN {
            // Each input component is a component of its own (jcparam.c:399-406).
            // An application that knows it wrote one component does not expect
            // to be asked for the planes of three.
            c.input_components
        } else {
            default_num_components_for(colorspace)
        };
        if !(1..=MAX_COMPONENTS as c_int).contains(&c.num_components) {
            invoke_error_exit_parm2(
                cinfo,
                JERR_COMPONENT_COUNT,
                c.num_components,
                MAX_COMPONENTS as c_int,
            );
            return;
        }
        // JFIF header is only valid for grayscale and YCbCr per spec.
        let jfif_applicable: bool = matches!(colorspace, JCS_GRAYSCALE | JCS_YCBCR);
        c.write_JFIF_header = if jfif_applicable && priv_state.write_jfif {
            1
        } else {
            0
        };
        // Adobe marker for CMYK / YCCK / RGB.
        c.write_Adobe_marker = matches!(colorspace, JCS_RGB | JCS_CMYK | JCS_YCCK) as CBoolean;
        apply_colorspace_defaults(c, priv_state);
    })
}

/// `jpeg_set_defaults(cinfo)` — populate default compression parameters,
/// mirroring libjpeg `jcparam.c::jpeg_set_defaults`. Requires the caller to
/// have already set `in_color_space`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_set_defaults(cinfo: *mut c_void) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        // Back to lossy compression, before the colorspace is chosen
        // (jcparam.c:224). The compressor may have written a lossless image.
        if let Some(priv_state) = unsafe { priv_compress_from_ptr(c.master) } {
            priv_state.lossless_predictor = 0;
            priv_state.lossless_point_transform = 0;
        }
        // JPEG_LIB_VERSION >= 70: 1:1 scaling by default.
        c.scale_num = 1;
        c.scale_denom = 1;
        // Default arithmetic-coding conditioning: L=0, U=1, K=5 per spec.
        c.arith_dc_L = [0; 16];
        c.arith_dc_U = [1; 16];
        c.arith_ac_K = [5; 16];
        c.num_scans = 0;
        c.scan_info = std::ptr::null();
        c.raw_data_in = 0;
        c.arith_code = 0;
        // 12-bit precision forces optimize_coding so valid tables get computed
        // (libjpeg's builtin standard tables are only valid for 8-bit).
        c.optimize_coding = if c.data_precision == 12 { 1 } else { 0 };
        c.CCIR601_sampling = 0;
        // JPEG_LIB_VERSION >= 70: apply fancy downsampling by default.
        c.do_fancy_downsampling = 1;
        c.smoothing_factor = 0;
        c.dct_method = 0; // JDCT_ISLOW (JDCT_DEFAULT)
        c.restart_interval = 0;
        c.restart_in_rows = 0;
        // Default JFIF 1.01 marker parameters; actual emission decided by
        // jpeg_set_colorspace based on the selected JPEG color space.
        c.JFIF_major_version = 1;
        c.JFIF_minor_version = 1;
        c.density_unit = 0;
        c.X_density = 1;
        c.Y_density = 1;
        c.progressive_mode = 0;
        // Apply the defaults that flow from `in_color_space` → `jpeg_color_space`.
        unsafe { jpeg_default_colorspace(cinfo) };
        // Default quality = 75 with baseline restriction per libjpeg.
        unsafe { jpeg_set_quality(cinfo, 75, 1) };
    })
}

/// `jpeg_set_quality(cinfo, quality, force_baseline)` — record the requested
/// quality and matching public scale factors. P4-85 tracks installation of
/// the scaled public tables and the `force_baseline` behavior; output currently
/// derives default tables from the private quality value at finish time.
///
/// The scaling curve matches libjpeg `jpeg_quality_scaling`; slots 0 and 1 of
/// `q_scale_factor[]` receive that scale per `jcparam.c::jpeg_set_quality`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_set_quality(
    cinfo: *mut c_void,
    quality: c_int,
    _force_baseline: CBoolean,
) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        let clamped: u8 = quality.clamp(1, 100) as u8;
        priv_state.quality = clamped;
        // JPEG_LIB_VERSION >= 70: record the scaled factor so downstream
        // table emission can re-scale at start-compress time.
        let scale: c_int = libjpeg_turbo_rs::quality_scaling(clamped) as c_int;
        c.q_scale_factor[0] = scale;
        c.q_scale_factor[1] = scale;
    })
}

// ---------------------------------------------------------------------------
// C2-2: jpeg_start_compress / jpeg_write_scanlines / jpeg_finish_compress.
// ---------------------------------------------------------------------------

/// Raise what upstream raises for `num_components` components, if it is too
/// many: `initial_setup` refuses more than `comp_info` can hold, and
/// `select_scan_parameters` more than one scan can, unless the application
/// brings a scan script, which this port does not read (P4-91).
///
/// Returns whether it raised.
fn refuse_component_count(cinfo: *mut c_void, num_components: c_int) -> bool {
    let limit: usize = if num_components > MAX_COMPONENTS as c_int {
        MAX_COMPONENTS
    } else {
        MAX_COMPS_IN_SCAN
    };
    let refused: bool = num_components > limit as c_int;
    if refused {
        invoke_error_exit_parm2(cinfo, JERR_COMPONENT_COUNT, num_components, limit as c_int);
    }
    refused
}

/// The sampling factors of component `index`, or 1x1 if there is no such
/// component. Both are the application's to write until the image starts.
fn component_sampling(c: &JpegCompressPublic, index: usize) -> (c_int, c_int) {
    let components: usize = c.num_components.clamp(0, MAX_COMPONENTS as c_int) as usize;
    if index >= components || c.comp_info.is_null() {
        return (1, 1);
    }
    // SAFETY: `comp_info` is this library's array of `MAX_COMPONENTS` entries
    // or the application's own, which has at least `num_components`.
    unsafe {
        let component: *const JpegComponentInfoPublic = c.comp_info.add(index);
        ((*component).h_samp_factor, (*component).v_samp_factor)
    }
}

/// Give every component the factors 1x1, as upstream does for lossless mode.
fn reset_sampling(c: &mut JpegCompressPublic) {
    if c.comp_info.is_null() {
        return;
    }
    for index in 0..c.num_components.clamp(0, MAX_COMPONENTS as c_int) as usize {
        // SAFETY: as in `component_sampling`.
        let component: &mut JpegComponentInfoPublic = unsafe { &mut *c.comp_info.add(index) };
        component.h_samp_factor = 1;
        component.v_samp_factor = 1;
    }
}

/// Fill the fields that `jcmaster.c`'s `initial_setup` derives from the size of
/// the image and the sampling factors: the largest factors, the sizes of each
/// component, and the number of iMCU rows. An application may read them after
/// `jpeg_start_compress`, as libtiff does to size its rows of raw data, and
/// `transupp.c` reads them after `jpeg_write_coefficients`.
///
/// `width_in_blocks` and `height_in_blocks` count the blocks that have samples
/// of the image, not those that fill the last MCU. The encoder computes the
/// padded extent on its own.
///
/// The caller has refused more components than `comp_info` can hold.
fn publish_component_sizes(
    c: &mut JpegCompressPublic,
    (width, height): (JDimension, JDimension),
    data_unit: c_int,
) {
    let (mut max_h, mut max_v): (c_int, c_int) = (1, 1);
    for index in 0..MAX_COMPONENTS {
        let (h, v): (c_int, c_int) = component_sampling(c, index);
        max_h = max_h.max(h);
        max_v = max_v.max(v);
    }
    c.max_h_samp_factor = max_h;
    c.max_v_samp_factor = max_v;
    let (max_h, max_v, unit): (u64, u64, u64) = (max_h as u64, max_v as u64, data_unit as u64);
    c.total_iMCU_rows = ceil_scaled(height, 1, max_v * unit);
    if c.comp_info.is_null() {
        return;
    }
    for index in 0..c.num_components.max(0) as usize {
        let (h, v): (c_int, c_int) = component_sampling(c, index);
        let (h, v): (u64, u64) = (h.max(1) as u64, v.max(1) as u64);
        // SAFETY: as in `component_sampling`, and `index` is below
        // `num_components`.
        let component: &mut JpegComponentInfoPublic = unsafe { &mut *c.comp_info.add(index) };
        component.component_index = index as c_int;
        component.dct_h_scaled_size = data_unit;
        component.dct_v_scaled_size = data_unit;
        component.width_in_blocks = ceil_scaled(width, h, max_h * unit);
        component.height_in_blocks = ceil_scaled(height, v, max_v * unit);
        component.downsampled_width = ceil_scaled(width, h, max_h);
        component.downsampled_height = ceil_scaled(height, v, max_v);
        component.component_needed = 1;
    }
}

/// What upstream raises for the sampling factors at the start of an image, if
/// it refuses them: `initial_setup` takes 1 to 4, the downsampler, which only
/// `rows` of pixels go through, whole ratios, and an interleaved scan has at
/// most ten blocks in an MCU. An application that brings a scan script may
/// avoid that scan, and this port does not read the script (P4-91).
///
/// The caller has refused more components than `comp_info` can hold.
fn refused_sampling(c: &JpegCompressPublic, rows: bool) -> Option<ClassicRaise> {
    let factors: [(c_int, c_int); MAX_COMPONENTS] =
        std::array::from_fn(|index: usize| component_sampling(c, index));
    let valid = |factor: c_int| (1..=MAX_SAMP_FACTOR).contains(&factor);
    let max_h: c_int = factors.iter().map(|&(h, _)| h).max().unwrap_or(1);
    let max_v: c_int = factors.iter().map(|&(_, v)| v).max().unwrap_or(1);
    let blocks = || -> c_int {
        let components: usize = c.num_components.max(0) as usize;
        factors.iter().take(components).map(|&(h, v)| h * v).sum()
    };
    let code: c_int = if !factors.iter().all(|&(h, v)| valid(h) && valid(v)) {
        JERR_BAD_SAMPLING
    } else if rows
        && factors
            .iter()
            .any(|&(h, v)| max_h % h != 0 || max_v % v != 0)
    {
        JERR_FRACT_SAMPLE_NOTIMPL
    } else if c.num_components > 1 && c.scan_info.is_null() && blocks() > C_MAX_BLOCKS_IN_MCU {
        JERR_BAD_MCU_SIZE
    } else {
        return None;
    };
    Some(ClassicRaise { code, parm: None })
}

/// The subsampling with these factors of the first component and 1x1 for the
/// others, if the encoder has it.
fn standard_subsampling(luma: (c_int, c_int)) -> Option<libjpeg_turbo_rs::Subsampling> {
    use libjpeg_turbo_rs::Subsampling;
    match luma {
        (1, 1) => Some(Subsampling::S444),
        (2, 1) => Some(Subsampling::S422),
        (2, 2) => Some(Subsampling::S420),
        (1, 2) => Some(Subsampling::S440),
        (4, 1) => Some(Subsampling::S411),
        (1, 4) => Some(Subsampling::S441),
        (4, 2) => Some(Subsampling::S410),
        (2, 4) => Some(Subsampling::S24),
        _ => None,
    }
}

/// The subsampling of planes that the application brings, if the encoder can
/// write them: one component, or three of which only the first may have other
/// factors than 1x1. The planes have the size that the factors give them, so
/// no other subsampling can stand in.
fn raw_data_subsampling(c: &JpegCompressPublic) -> Option<libjpeg_turbo_rs::Subsampling> {
    match c.num_components {
        1 => Some(libjpeg_turbo_rs::Subsampling::S444),
        3 if (1..3).all(|index: usize| component_sampling(c, index) == (1, 1)) => {
            standard_subsampling(component_sampling(c, 0))
        }
        _ => None,
    }
}

/// Derive the chroma subsampling that applies to the YCbCr luma channel,
/// consulting `comp_info[0]` since that's what cjpeg-style callers set. Rows of
/// pixels can be encoded with any subsampling, so factors that the encoder does
/// not have become 4:4:4 (P4-92). With four components those are 4x2 and 2x4
/// too: an MCU would have eleven blocks. The start lets them pass only for a
/// scan script, which this port does not read (P4-91).
fn subsampling_from_comp_info(
    c: &JpegCompressPublic,
    num_components: c_int,
) -> libjpeg_turbo_rs::Subsampling {
    if num_components < 2 {
        // Grayscale has no meaningful subsampling; S444 is the default.
        return libjpeg_turbo_rs::Subsampling::S444;
    }
    use libjpeg_turbo_rs::Subsampling;
    match standard_subsampling(component_sampling(c, 0)) {
        Some(Subsampling::S410 | Subsampling::S24) if num_components > 3 => Subsampling::S444,
        subsampling => subsampling.unwrap_or(Subsampling::S444),
    }
}

/// Resolve the input `PixelFormat` matching the caller's `in_color_space`
/// and `input_components`. Falls back to `Rgb` when we don't recognise
/// the space; writers handle grayscale explicitly.
fn input_pixel_format(c: &JpegCompressPublic) -> PixelFormat {
    if let Some(pf) = jcs_to_pixel_format_for_input(c.in_color_space) {
        return pf;
    }
    match c.input_components {
        1 => PixelFormat::Grayscale,
        3 => PixelFormat::Rgb,
        4 => PixelFormat::Cmyk,
        _ => PixelFormat::Rgb,
    }
}

/// `jpeg_start_compress(cinfo, write_all_tables)`.
///
/// Transitions the state machine into SCANNING and primes the staging
/// buffer. Actual entropy coding happens inside `jpeg_finish_compress`
/// once all scanlines are present — libjpeg lets callers stream rows
/// either way, but our Rust-side encoder takes the entire image up
/// front, so we accumulate.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_start_compress(cinfo: *mut c_void, _write_all_tables: CBoolean) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        let lossless: bool = priv_state.lossless_predictor != 0;
        if lossless {
            // jcmaster.c:752-762 turns these off, so the factors that
            // `jpeg_set_defaults` chose for a lossy image are no error.
            c.raw_data_in = 0;
            c.smoothing_factor = 0;
            reset_sampling(c);
        }
        c.next_scanline = 0;

        calc_compress_jpeg_dimensions(c, lossless);

        let input_components: usize = c.input_components.max(1) as usize;
        let width: usize = c.image_width as usize;
        let height: usize = c.image_height as usize;
        // Checked: this sizes the staging buffer every scanline is copied
        // into. `width * input_components` already overflows a 32-bit `usize`
        // for legal JPEG dimensions, and saturating to `usize::MAX` would ask
        // `resize` for the address space instead of reporting the geometry
        // (P4-139 criterion 3).
        // Upstream splits these two failures and so do we. A scanline whose
        // width is not representable is `JERR_WIDTH_OVERFLOW`
        // (`jcmaster.c:190-194`, a parameterless `ERREXIT`); the dimension cap
        // is `JERR_IMAGE_TOO_BIG`, which takes a `%u` parameter. Reporting the
        // former as the latter would also emit a message with an unfilled
        // parameter slot.
        let row_bytes: usize = match checked_samples_per_row(width, input_components) {
            Some(row) => row,
            None => {
                invoke_error_exit(cinfo, JERR_WIDTH_OVERFLOW);
                return;
            }
        };
        // Lossy JPEG admits 8 or 12 bits per sample, lossless 2..=16
        // (`jcmaster.c:196-208`, `ERREXIT1` with the offending value). The
        // order matters and is pinned by the oracle's mixed-invalid case:
        // upstream's `initial_setup` raises `JERR_WIDTH_OVERFLOW` for an
        // unrepresentable row *before* it looks at precision
        // (`jcmaster.c:190-208`), so this gate sits after the row check.
        // Until P4-154 (#538) the field was never read on the scanline path:
        // precision 9/12/16 all produced byte-identical 8-bit output with no
        // error.
        let precision_ok: bool = if lossless {
            (2..=16).contains(&c.data_precision)
        } else {
            c.data_precision == 8 || c.data_precision == 12
        };
        if !precision_ok {
            invoke_error_exit_parm(cinfo, JERR_BAD_PRECISION, c.data_precision);
            return;
        }
        if refuse_component_count(cinfo, c.num_components) {
            return;
        }
        if let Some(refusal) = refused_sampling(c, c.raw_data_in == 0) {
            refusal.raise(cinfo);
            return;
        }
        if c.raw_data_in != 0 {
            // Upstream writes raw data with every valid set of factors. This
            // encoder does not (P4-95), and says so before it takes a row.
            let Some(subsampling) = raw_data_subsampling(c) else {
                record_classic_error(
                    &mut priv_state.last_error,
                    "jpeg_start_compress: raw data with these sampling factors",
                    JERR_NOTIMPL,
                    None,
                )
                .raise(cinfo);
                return;
            };
            // What the application writes to `comp_info` from here on belongs
            // to its next image.
            priv_state.subsampling = subsampling;
        }
        publish_component_sizes(c, (c.image_width, c.image_height), c.min_DCT_v_scaled_size);
        priv_state.pixels_u8.clear();
        priv_state.pixels_u16.clear();
        // In raw-data mode we don't pre-allocate a pixel buffer — rows come
        // in via jpeg_write_raw_data instead.
        //
        // The span check belongs *inside* this branch for the same reason: in
        // raw mode there is no packed interleaved buffer, and the separately
        // allocated Y/Cb/Cr planes are each far smaller. Validating a
        // hypothetical packed span here would reject legal raw encodes that
        // upstream accepts — a 65500x11000 4:2:0 raw frame has a notional
        // packed RGB span over `isize::MAX` on a 32-bit target while every
        // plane it actually allocates fits comfortably.
        //
        // The row-width check above stays unconditional: `JERR_WIDTH_OVERFLOW`
        // is about the scanline geometry itself, which raw mode shares.
        if c.raw_data_in == 0 {
            let total_bytes: usize = match checked_staging_span(row_bytes, height, 1) {
                Some(total) => total,
                None => {
                    invoke_error_exit_parm(cinfo, JERR_OUT_OF_MEMORY, OOM_CASE_ALLOC_TOO_LARGE);
                    return;
                }
            };
            priv_state.pixels_u8.resize(total_bytes, 0);
        }
        // Reset raw-data accumulation buffers (both 8-bit and 12-bit).
        priv_state.raw_plane_buffers.clear();
        priv_state.raw_plane_buffers_12.clear();
        priv_state.raw_rows_filled.clear();
        priv_state.raw_plane_widths.clear();
        priv_state.raw_plane_heights.clear();
        priv_state.have_started = true;
        priv_state.tables_only = false;
        // When raw_data_in is set, the state machine uses CSTATE_RAW_OK
        // instead of CSTATE_SCANNING so jpeg_write_raw_data knows it is legal.
        // As in upstream only an image that nothing above refused gets there.
        c.global_state = if c.raw_data_in != 0 {
            CSTATE_RAW_OK
        } else {
            CSTATE_SCANNING
        };

        // Kick the destination manager via `init_destination` if installed so
        // the first write_scanline has a live staging buffer waiting.
        if !c.dest.is_null() {
            let dest: &JpegDestinationMgr = unsafe { &*c.dest };
            if let Some(init) = dest.init_destination {
                unsafe { init(cinfo) };
            }
        }
    })
}

/// `jpeg_write_scanlines(cinfo, scanlines, num_lines) -> JDIMENSION`.
///
/// Copies up to `num_lines` rows from the application's row-pointer
/// array into our accumulation buffer. Returns the number actually
/// stored (may be less when near the image bottom).
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `scanlines` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_write_scanlines(
    cinfo: *mut c_void,
    scanlines: *mut *mut u8,
    num_lines: JDimension,
) -> JDimension {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return 0,
        };
        // This is the *8-bit* entry point: a lossy compress requires exactly
        // `BITS_IN_JSAMPLE` (8), a lossless one 2..=8 (`jcapistd.c:92-105`,
        // `ERREXIT1`), checked before anything else — upstream raises it even
        // ahead of its state check. The gates disagree about lossy 12:
        // `jpeg_start_compress` admits it and this refuses it, an order the
        // C oracle pins (P4-154, #538).
        let lossless: bool = priv_state.lossless_predictor != 0;
        let precision_ok: bool = if lossless {
            (2..=8).contains(&c.data_precision)
        } else {
            c.data_precision == 8
        };
        if !precision_ok {
            invoke_error_exit_parm(cinfo, JERR_BAD_PRECISION, c.data_precision);
            return 0;
        }
        if scanlines.is_null() || num_lines == 0 {
            return 0;
        }
        let input_components: usize = c.input_components.max(1) as usize;
        // Checked: `row_bytes` becomes a `copy_nonoverlapping` length below,
        // reading through caller-supplied row pointers. A saturated
        // `usize::MAX` would read the address space rather than report the
        // geometry, and `width * components` overflows a 32-bit `usize` for
        // dimensions the header can legally declare (P4-139 criterion 3).
        let row_bytes: usize =
            match checked_samples_per_row(c.image_width as usize, input_components) {
                Some(bytes) => bytes,
                None => {
                    // Upstream's code for exactly this: a scanline width that
                    // is not representable (`jcmaster.c:190-194`).
                    invoke_error_exit(cinfo, JERR_WIDTH_OVERFLOW);
                    return 0;
                }
            };
        let total_rows: JDimension = c.image_height;
        let remaining: JDimension = total_rows.saturating_sub(c.next_scanline);
        let to_copy: JDimension = std::cmp::min(num_lines, remaining);
        if to_copy == 0 {
            return 0;
        }
        // SAFETY: caller guarantees `scanlines` holds `num_lines` row
        // pointers, each referencing at least `row_bytes` bytes.
        for i in 0..(to_copy as usize) {
            let row_ptr: *const u8 = unsafe { *scanlines.add(i) } as *const u8;
            if row_ptr.is_null() {
                break;
            }
            let dst_offset: usize = (c.next_scanline as usize + i) * row_bytes;
            let dst: &mut [u8] = &mut priv_state.pixels_u8[dst_offset..dst_offset + row_bytes];
            unsafe {
                std::ptr::copy_nonoverlapping(row_ptr, dst.as_mut_ptr(), row_bytes);
            }
        }
        c.next_scanline += to_copy;
        to_copy
    })
}

/// What a `run_*_and_flush` helper returns when the encode failed before any
/// byte reached the destination. The reason is already in `last_error`.
///
/// P4-100: these failures used to be discarded and the state reset to
/// `CSTATE_START` regardless, so a failed encode was indistinguishable from a
/// successful one — the caller got a clean return and, at best, an empty
/// file. Upstream has no single code for "the encoder refused"; this is the
/// documented default the native translator also uses for corrupt data.
const ENCODE_FAILED: ClassicRaise = ClassicRaise {
    code: JERR_BAD_DCT_COEF,
    parm: None,
};

/// Leave through `error_exit` after a panic that [`crate::unwind_guard!`]
/// caught, with the code for a codec that failed.
///
/// # Safety
///
/// `cinfo` must be NULL or satisfy the crate-level
/// [pointer contract](crate#pointer-contract).
#[doc(hidden)]
pub unsafe fn raise_caught_panic(cinfo: *mut c_void) {
    ENCODE_FAILED.raise(cinfo);
}

/// Actually invoke the Rust encoder over the accumulated pixels. On
/// success, push the resulting bytes through the installed destination
/// manager (via `empty_output_buffer` flushes + `term_destination`).
fn run_encoder_and_flush(
    c: &mut JpegCompressPublic,
    priv_state: &mut CompressPrivate,
) -> Result<(), ClassicRaise> {
    let width: usize = c.image_width as usize;
    let height: usize = c.image_height as usize;
    if width == 0 || height == 0 {
        return Err(ENCODE_FAILED);
    }
    let pf: PixelFormat = input_pixel_format(c);
    let subsamp: libjpeg_turbo_rs::Subsampling = subsampling_from_comp_info(c, c.num_components);
    priv_state.subsampling = subsamp;

    let restart_interval: u16 = c.restart_interval.min(u16::MAX as c_uint) as u16;
    let restart_in_rows: u16 = c.restart_in_rows.clamp(0, u16::MAX as c_int) as u16;
    let baseline_restart_interval: u16 = if restart_in_rows > 0 {
        // For a non-progressive interleaved scan, libjpeg converts the public
        // row count into MCUs once during initial_setup. Progressive writers
        // instead retain restart_in_rows and derive the interval per scan.
        let data_unit: u32 = c.min_DCT_h_scaled_size.max(1) as u32;
        // C's master selection disables chroma subsampling for lossless
        // output before per_scan_setup, so a lossless MCU is one sample wide
        // even if jpeg_set_defaults initially installed 2x2 factors.
        let effective_max_h: u32 = if priv_state.lossless_predictor != 0 {
            1
        } else {
            c.max_h_samp_factor.max(1) as u32
        };
        let mcu_width: u32 = effective_max_h.saturating_mul(data_unit).max(1);
        let jpeg_width: u32 = if c.jpeg_width != 0 {
            c.jpeg_width
        } else {
            c.image_width
        };
        let mcus_per_row: u32 = jpeg_width.div_ceil(mcu_width);
        (restart_in_rows as u32)
            .saturating_mul(mcus_per_row)
            .min(u16::MAX as u32) as u16
    } else {
        restart_interval
    };
    let dct_method = libjpeg_turbo_rs::DctMethod::IsLow;

    // Choose encode variant based on parameters captured earlier.
    let bytes_result = if priv_state.lossless_predictor != 0 {
        // The precision the P4-154 gate accepted (2..=8 on this 8-bit path)
        // reaches the encoder: SOF3 and the predictor arithmetic use it.
        // Hardcoding 8 here silently substituted an 8-bit stream for an
        // accepted low-precision request (#538 review).
        libjpeg_turbo_rs::encode::pipeline::compress_lossless_extended_precision(
            &priv_state.pixels_u8,
            width,
            height,
            pf,
            priv_state.lossless_predictor,
            priv_state.lossless_point_transform,
            baseline_restart_interval,
            c.data_precision as u8,
        )
    } else if c.progressive_mode != 0 && c.arith_code != 0 {
        libjpeg_turbo_rs::encode::pipeline::compress_arithmetic_progressive(
            &priv_state.pixels_u8,
            width,
            height,
            pf,
            priv_state.quality,
            subsamp,
            dct_method,
            restart_interval,
            restart_in_rows,
            None,
        )
    } else if c.progressive_mode != 0 {
        libjpeg_turbo_rs::encode::pipeline::compress_progressive_with_restart(
            &priv_state.pixels_u8,
            width,
            height,
            pf,
            priv_state.quality,
            subsamp,
            dct_method,
            restart_interval,
            restart_in_rows,
            None,
        )
    } else if c.arith_code != 0 {
        libjpeg_turbo_rs::encode::pipeline::compress_arithmetic(
            &priv_state.pixels_u8,
            width,
            height,
            pf,
            priv_state.quality,
            subsamp,
            dct_method,
            baseline_restart_interval,
            None,
        )
    } else if c.optimize_coding != 0 || c.smoothing_factor != 0 {
        libjpeg_turbo_rs::encode::pipeline::compress_optimized_with_params(
            &libjpeg_turbo_rs::encode::pipeline::CompressParams::new(
                &priv_state.pixels_u8,
                width,
                height,
                pf,
                priv_state.quality,
                subsamp,
            )
            .dct_method(dct_method)
            .restart_interval(baseline_restart_interval)
            .smoothing_factor(c.smoothing_factor.clamp(0, 100) as u8)
            .optimize_huffman(c.optimize_coding != 0),
        )
    } else {
        libjpeg_turbo_rs::encode::pipeline::compress_with_params(
            &libjpeg_turbo_rs::encode::pipeline::CompressParams::new(
                &priv_state.pixels_u8,
                width,
                height,
                pf,
                priv_state.quality,
                subsamp,
            )
            .dct_method(dct_method)
            .restart_interval(baseline_restart_interval),
        )
    };

    // Encode + marker injection + push live entirely inside this scope
    // so the encoded `Vec`(s) drop on block exit, before the flush is
    // judged. A flush failure is raised by `jpeg_finish_compress` after
    // this helper returns (P4-302), and that `error_exit` may `longjmp`
    // past Rust destructors, so nothing heap-owning may outlive the
    // helper. Capture only the boolean status.
    let push_status: Option<bool> = (|| -> Option<bool> {
        let encoded: Vec<u8> = match bytes_result {
            Ok(b) => b,
            Err(e) => {
                priv_state.last_error =
                    CString::new(format!("jpeg_finish_compress: {e}")).unwrap_or_default();
                return None;
            }
        };
        // Inject application-supplied markers right after SOI. The
        // no-marker branch *moves* `encoded` into `with_markers`; the
        // with-marker branch borrows `encoded`, so we explicitly drop
        // it after the borrow ends.
        let with_markers: Vec<u8> =
            if priv_state.pending_markers.is_empty() && priv_state.icc_profile.is_none() {
                encoded
            } else {
                let injected = inject_markers_after_soi(&encoded, priv_state);
                drop(encoded);
                injected
            };
        let ok = push_bytes_through_dest_mgr(c, priv_state, &with_markers);
        drop(with_markers);
        Some(ok)
    })();

    match push_status {
        None => Err(ENCODE_FAILED),
        Some(completed) => finish_dest_flush(priv_state, completed),
    }
}

/// Emit `encoded` JPEG bytes by writing into the destination manager's
/// `next_output_byte` buffer, invoking `empty_output_buffer` whenever
/// the staging buffer fills.
///
/// Returns `true` on completion (`term_destination` invoked). Returns
/// `false` when the destination manager returned `FALSE` from
/// `empty_output_buffer`; in that case `term_destination` is *not*
/// called. Neither value is the whole verdict: a library destination
/// manager records an I/O or allocation failure in its `pending_error`
/// and may still return `TRUE` (a failed final write in
/// `term_destination`) or `FALSE`. So the caller drops any local heap
/// state and passes *either* result to `finish_dest_flush`, which returns
/// the recorded failure or `JERR_CANT_SUSPEND`; the `extern "C"` entry
/// point raises that through `cinfo->err->error_exit` (P4-302). Doing
/// the `error_exit` here directly would `longjmp` past live Rust `Vec`
/// allocations on the caller's stack, leaking them — so the contract
/// is split: this function reports the status, the caller signals it.
///
/// libjpeg.txt §5.5 defines suspension at the `jpeg_write_scanlines`
/// boundary: the entropy coder's `empty_output_buffer` FALSE return
/// propagates up through `process_data` so `jpeg_write_scanlines` can
/// return a row count short of the requested rows. The shim's
/// deferred-encode architecture cannot honor that contract — by the
/// time the bytes reach this function the entire stream is already
/// encoded. The honest response is `JERR_CANT_SUSPEND` (upstream code
/// 25 at `JPEG_LIB_VERSION = 80`, exact message "Suspension not
/// allowed here") — anything else either silently drops bytes (the
/// pre-fix defect) or invents a non-upstream resume contract.
#[must_use = "pass the result, TRUE or FALSE, to `finish_dest_flush` and raise what it returns"]
fn push_bytes_through_dest_mgr(
    c: &mut JpegCompressPublic,
    _priv_state: &mut CompressPrivate,
    encoded: &[u8],
) -> bool {
    if c.dest.is_null() {
        return true;
    }
    let mut offset: usize = 0;
    while offset < encoded.len() {
        let need_refill: bool = {
            let dest: &JpegDestinationMgr = unsafe { &*c.dest };
            dest.free_in_buffer == 0 || dest.next_output_byte.is_null()
        };
        if need_refill {
            let empty_fn: Option<unsafe extern "C" fn(*mut c_void) -> CBoolean> =
                unsafe { (*c.dest).empty_output_buffer };
            if let Some(f) = empty_fn {
                let rc: CBoolean = unsafe { f(c as *mut JpegCompressPublic as *mut c_void) };
                if rc == 0 {
                    // Consumer signalled suspension. Skip `term_destination`
                    // and propagate the status to the caller without
                    // calling `error_exit` here (that would `longjmp`
                    // past live Rust `Vec` allocations on the caller's
                    // stack, leaking them).
                    return false;
                }
            } else {
                // No `empty_output_buffer` and no room left. Upstream cannot
                // reach this (the callback is mandatory), and continuing would
                // publish a truncated stream as a success — the exact defect
                // this function's contract forbids. Report it as suspension so
                // the caller raises an error instead.
                return false;
            }
        }
        let (dst_ptr, capacity): (*mut u8, usize) = {
            let dest: &JpegDestinationMgr = unsafe { &*c.dest };
            (dest.next_output_byte, dest.free_in_buffer)
        };
        if dst_ptr.is_null() || capacity == 0 {
            // An application manager returned TRUE from `empty_output_buffer`
            // without actually granting space. Same reasoning as above: never
            // silently drop the remaining bytes.
            return false;
        }
        let take: usize = std::cmp::min(capacity, encoded.len() - offset);
        unsafe {
            std::ptr::copy_nonoverlapping(encoded.as_ptr().add(offset), dst_ptr, take);
            let dest: &mut JpegDestinationMgr = &mut *c.dest;
            dest.next_output_byte = dst_ptr.add(take);
            dest.free_in_buffer -= take;
        }
        offset += take;
    }
    // IMPORTANT: do NOT zero `next_output_byte` / `free_in_buffer`
    // after `term_destination` returns. Pillow's `_imaging.so`
    // `ImagingJpegEncode` computes `bytes_written = state->bytes -
    // free_in_buffer` by reading `cinfo->dest->free_in_buffer`
    // *after* this function returns; clobbering it to 0 made Pillow
    // see a phantom write equal to its full buffer size (or, when
    // its outer wrapper validated the count, fall through to "0
    // bytes" and write an empty file). Leave the destination state
    // exactly as `term_destination` left it so the caller can
    // compute its own byte count.
    let term_fn: Option<unsafe extern "C" fn(*mut c_void)> = unsafe { (*c.dest).term_destination };
    if let Some(f) = term_fn {
        unsafe {
            f(c as *mut JpegCompressPublic as *mut c_void);
        }
    }
    true
}

/// Consume the failure the library destination manager recorded, if any.
///
/// Safe to reach through `&mut CompressPrivate` because no destination
/// callback is running at this point — see the `OwnedDestMgr` note on why the
/// callbacks themselves must not take this route.
fn take_pending_dest_error(priv_state: &mut CompressPrivate) -> Option<(c_int, Option<c_int>)> {
    let mgr: *mut OwnedDestMgr = priv_state.dest_mgr.as_ref()?.as_ptr();
    // SAFETY: the live published manager; a `&mut` to the one field, ended
    // before this returns, with no callback running.
    unsafe { (*mgr).pending_error.take() }
}

/// Close out a `push_bytes_through_dest_mgr` call: record whatever the
/// destination manager signalled, and return it for the caller to raise
/// through `cinfo->err->error_exit`.
///
/// Two distinct failures arrive here. A library destination manager that hit
/// an I/O or allocation failure recorded its upstream `JERR_*` code in
/// `pending_dest_error` (it cannot `longjmp` from inside the callback without
/// leaking the encoded buffer — see the field's documentation). An
/// *application-supplied* manager that returned `FALSE` from
/// `empty_output_buffer` is asking for suspension, which the deferred-encode
/// shim cannot honour, so it gets `JERR_CANT_SUSPEND`.
///
/// Returned, not raised: every caller but `jpeg_write_tables` is a
/// `run_*_and_flush` helper whose `c` and `priv_state` are protected
/// reference arguments, and an `error_exit` that destroys the compressor frees
/// the private state under them (P4-302). The `extern "C"` frame raises it,
/// after the helper's own heap allocations are gone — `error_exit` normally
/// `longjmp`s away.
fn finish_dest_flush(
    priv_state: &mut CompressPrivate,
    completed: bool,
) -> Result<(), ClassicRaise> {
    if let Some((code, parm)) = take_pending_dest_error(priv_state) {
        let context: &str = match code {
            JERR_FILE_WRITE => {
                "destination stream rejected the encoded bytes (short write or \
                 stream error at flush) — JERR_FILE_WRITE"
            }
            JERR_OUT_OF_MEMORY => {
                "could not grow the jpeg_mem_dest output buffer — JERR_OUT_OF_MEMORY"
            }
            _ => "destination manager reported a fatal error",
        };
        // The OOM cases carry upstream's `ERREXIT1` payload (`jdatadst.c`
        // case 12 for the growth failure, 13 for an overflowing doubling);
        // case 12 is reachable since P4-120's allocation-failure injection.
        return Err(record_classic_error(
            &mut priv_state.last_error,
            context,
            code,
            parm,
        ));
    }
    if !completed {
        return Err(record_classic_error(
            &mut priv_state.last_error,
            "destination manager returned FALSE from empty_output_buffer; \
             upstream-style suspension is not supported at the flush boundary \
             — see push_bytes_through_dest_mgr in jpeglib.rs",
            JERR_CANT_SUSPEND,
            None,
        ));
    }
    Ok(())
}

/// Construct a new byte buffer that inserts pending APPn markers and
/// (optionally) the ICC_PROFILE chunks at libjpeg's standard insertion
/// point: immediately after SOI plus any automatic JFIF (APP0) or Adobe
/// (APP14) header that the encoder already emitted. Caller-supplied
/// markers must land *after* those identifying segments to preserve the
/// JFIF expected ordering and to match libjpeg's `write_marker` flow.
fn inject_markers_after_soi(encoded: &[u8], priv_state: &CompressPrivate) -> Vec<u8> {
    if encoded.len() < 2 || encoded[0] != 0xFF || encoded[1] != 0xD8 {
        // Not a JPEG stream — leave untouched.
        return encoded.to_vec();
    }
    // Walk past SOI and any leading JFIF/APP14 segments so injected
    // markers slot in *after* the encoder's automatic header.
    let split: usize = scan_past_jfif_app14(encoded);
    let mut out: Vec<u8> = Vec::with_capacity(encoded.len() + 64);
    out.extend_from_slice(&encoded[..split]);

    // Emit APPn markers the caller requested via jpeg_write_marker.
    for (code, data) in &priv_state.pending_markers {
        write_marker_segment(&mut out, *code, data);
    }
    // Emit ICC profile via the standard APP2 multi-chunk layout.
    if let Some(icc) = &priv_state.icc_profile {
        write_app2_icc_inline(&mut out, icc);
    }
    out.extend_from_slice(&encoded[split..]);
    out
}

/// Return the byte offset just past SOI plus any leading JFIF (APP0 with
/// "JFIF\0" identifier) and Adobe (APP14 with "Adobe" identifier) marker
/// segments. Falls back to byte 2 (just past SOI) for non-JPEG inputs or
/// when no JFIF/APP14 is present.
fn scan_past_jfif_app14(encoded: &[u8]) -> usize {
    if encoded.len() < 4 || encoded[0] != 0xFF || encoded[1] != 0xD8 {
        return encoded.len().min(2);
    }
    let mut p: usize = 2;
    loop {
        if p + 4 > encoded.len() {
            break;
        }
        if encoded[p] != 0xFF {
            break;
        }
        let marker: u8 = encoded[p + 1];
        let seg_len: usize = ((encoded[p + 2] as usize) << 8) | encoded[p + 3] as usize;
        if seg_len < 2 || p + 2 + seg_len > encoded.len() {
            break;
        }
        let payload: &[u8] = &encoded[p + 4..p + 2 + seg_len];
        let is_jfif: bool = marker == 0xE0 && payload.starts_with(b"JFIF\0");
        let is_adobe: bool = marker == 0xEE && payload.starts_with(b"Adobe");
        if is_jfif || is_adobe {
            p += 2 + seg_len;
            continue;
        }
        break;
    }
    p
}

/// Emit APP2 "ICC_PROFILE" chunks in the standard multi-segment layout.
/// Ported from `src/encode/marker_writer.rs::write_app2_icc` so the
/// classic `jpeg_write_icc_profile` path doesn't have to cross a
/// private module boundary.
fn write_app2_icc_inline(buf: &mut Vec<u8>, profile: &[u8]) {
    const ICC_OVERHEAD: usize = 14;
    const MAX_DATA: usize = 65533 - ICC_OVERHEAD;
    let num_markers: usize = profile.len().div_ceil(MAX_DATA);
    let mut offset: usize = 0;
    for seq in 1..=num_markers {
        let chunk_len: usize = (profile.len() - offset).min(MAX_DATA);
        let marker_len: u16 = (ICC_OVERHEAD + chunk_len) as u16 + 2;
        buf.push(0xFF);
        buf.push(0xE2);
        buf.extend_from_slice(&marker_len.to_be_bytes());
        buf.extend_from_slice(b"ICC_PROFILE\0");
        buf.push(seq as u8);
        buf.push(num_markers as u8);
        buf.extend_from_slice(&profile[offset..offset + chunk_len]);
        offset += chunk_len;
    }
}

/// Write a single `marker_code` segment with `data`. The length field is
/// `len + 2` (includes the length word itself); oversized segments are
/// truncated to fit libjpeg's 65533-byte data limit.
fn write_marker_segment(out: &mut Vec<u8>, marker_code: c_int, data: &[u8]) {
    const MAX_DATA: usize = 65533;
    let len: usize = std::cmp::min(data.len(), MAX_DATA);
    let code: u8 = (marker_code & 0xFF) as u8;
    out.push(0xFF);
    out.push(code);
    let seg_len: u16 = (len as u16).wrapping_add(2);
    out.push((seg_len >> 8) as u8);
    out.push((seg_len & 0xFF) as u8);
    out.extend_from_slice(&data[..len]);
}

/// `jpeg_finish_compress(cinfo)` — close the datastream, flush to sink.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_finish_compress(cinfo: *mut c_void) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        // P4-106: upstream's state gate, verbatim (jcapimin.c:184-190):
        //
        //   if (state == CSTATE_SCANNING || state == CSTATE_RAW_OK) {
        //     if (next_scanline < image_height) ERREXIT(JERR_TOO_LITTLE_DATA);
        //     ...
        //   } else if (state != CSTATE_WRCOEFS)
        //     ERREXIT1(JERR_BAD_STATE, state);
        //
        // Both scanline and raw-data encodes advance `next_scanline`, so the
        // row check covers RAW_OK exactly as upstream does — an earlier
        // version of this exempted the raw path, which would have let a
        // short raw encode through.
        match c.global_state {
            CSTATE_SCANNING | CSTATE_RAW_OK => {
                if c.next_scanline < c.image_height {
                    let short_by: c_int = c.image_height.saturating_sub(c.next_scanline) as c_int;
                    priv_state.have_started = false;
                    record_classic_error(
                        &mut priv_state.last_error,
                        "jpeg_finish_compress: image is short by rows that were never written",
                        JERR_TOO_LITTLE_DATA,
                        Some(short_by),
                    )
                    .raise(cinfo);
                    return;
                }
            }
            CSTATE_WRCOEFS => {}
            other => {
                // Covers a finish with no matching start (still CSTATE_START)
                // and any other out-of-order call.
                record_classic_error(
                    &mut priv_state.last_error,
                    "jpeg_finish_compress: called in a state that cannot finish an image",
                    JERR_BAD_STATE,
                    Some(other),
                )
                .raise(cinfo);
                return;
            }
        }
        if !priv_state.have_started {
            record_classic_error(
                &mut priv_state.last_error,
                "jpeg_finish_compress: called without a matching jpeg_start_compress",
                JERR_BAD_STATE,
                Some(c.global_state),
            )
            .raise(cinfo);
            return;
        }
        priv_state.have_started = false;
        // CSTATE_WRCOEFS branch: jpegtran-style lossless transcode flow.
        // Emit the bytes from the coefficient handle stashed by the matching
        // `jpeg_write_coefficients` call. Otherwise fall through to the
        // pixel-encoding path.
        let flushed: Result<(), ClassicRaise> = if c.global_state == CSTATE_WRCOEFS {
            run_coefficient_writer_and_flush(c, priv_state)
        } else if c.raw_data_in != 0 {
            // Raw-data encode path: flush accumulated per-component planes
            // collected by jpeg_write_raw_data / jpeg12_write_raw_data.
            // Dispatch on `data_precision`: 12-bit goes through the
            // `compress_raw_12` backend (i16 planes), every other precision
            // through the 8-bit `compress_raw` backend (u8 planes).
            if c.data_precision == 12 {
                run_raw_encoder_12_and_flush(c, priv_state)
            } else {
                run_raw_encoder_and_flush(c, priv_state)
            }
        } else {
            run_encoder_and_flush(c, priv_state)
        };
        // Markers belong to the image they were written for. Upstream sends
        // them out as they are written; here they were queued for this call.
        priv_state.pending_markers.clear();
        priv_state.icc_profile = None;

        if let Err(failure) = flushed {
            // P4-100: report the failure — exactly once, since the helpers
            // only record it — and leave the handle in its failed state:
            // upstream's `error_exit` normally `longjmp`s out, and the
            // application is then required to call `jpeg_abort_compress` /
            // `jpeg_destroy_compress`. Raised here, where `c` and
            // `priv_state` are locals, because the handler may destroy the
            // compressor (P4-302).
            failure.raise(cinfo);
            return;
        }
        c.global_state = CSTATE_START;
    })
}

// ---------------------------------------------------------------------------
// C2-3: jpeg_add_quant_table / jpeg_default_qtables / jpeg_quality_scaling
// / jpeg_simple_progression / jpeg_enable_lossless / jpeg_suppress_tables.
// ---------------------------------------------------------------------------

/// `jpeg_quality_scaling(quality) -> int`.
///
/// Same formula as libjpeg and our existing Rust-side
/// `libjpeg_turbo_rs::quality_scaling`, wrapped for the libjpeg signature.
#[no_mangle]
pub extern "C" fn jpeg_quality_scaling(quality: c_int) -> c_int {
    crate::unwind_guard!(-1, {
        let q: u8 = quality.clamp(1, 100) as u8;
        libjpeg_turbo_rs::quality_scaling(q) as c_int
    })
}

/// `jpeg_add_quant_table(cinfo, which_tbl, basic_table, scale_factor,
///                       force_baseline)`.
///
/// Installs a quantization table at slot `which_tbl` (0..3). `basic_table`
/// is in natural order, 64 entries. `scale_factor` matches libjpeg: 100
/// leaves the table unchanged; smaller values scale toward finer quant,
/// larger toward coarser. When `force_baseline` is non-zero, all entries
/// are clamped to 1..255 for baseline JPEG compatibility.
///
/// The native encoder accepts raw tables, but this classic boundary currently
/// stores them only in private state and does not apply them at
/// `jpeg_finish_compress` time. P4-85 tracks that output no-op plus the public
/// slot and `force_baseline` semantics.
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `basic_table` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_add_quant_table(
    cinfo: *mut c_void,
    which_tbl: c_int,
    basic_table: *const u32,
    scale_factor: c_int,
    _force_baseline: CBoolean,
) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        if basic_table.is_null() || !(0..4).contains(&which_tbl) {
            return;
        }
        // SAFETY: libjpeg callers pass a 64-entry `const unsigned int *`.
        let src: &[u32] = unsafe { std::slice::from_raw_parts(basic_table, 64) };
        // Apply scale_factor per libjpeg formula:
        //   quant = (basic * scale + 50) / 100
        // clamped to 1..32767 (or 1..255 if force_baseline).
        let mut scaled: [u16; 64] = [0u16; 64];
        let scale: i64 = scale_factor as i64;
        for (i, &v) in src.iter().enumerate() {
            let s: i64 = (v as i64 * scale + 50) / 100;
            let clamped: i64 = s.clamp(1, 32767);
            scaled[i] = clamped as u16;
        }
        while priv_state.quant_tables.len() <= which_tbl as usize {
            priv_state.quant_tables.push(None);
        }
        priv_state.quant_tables[which_tbl as usize] = Some(scaled);
    })
}

/// `jpeg_default_qtables(cinfo, force_baseline)`.
///
/// Installs libjpeg's standard luma/chroma tables scaled to the current
/// `quality` factor. Matches the behaviour of calling
/// `jpeg_set_quality(cinfo, N, force_baseline)` with `quality == N`,
/// which is what the libjpeg convenience macro expands to when the
/// caller is past `jpeg_set_defaults`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_default_qtables(cinfo: *mut c_void, force_baseline: CBoolean) {
    crate::unwind_guard!(raise cinfo, (), {
        let quality: c_int = {
            let c: &JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
                Some(c) => c,
                None => return,
            };
            let priv_ptr: *mut c_void = c.master;
            let priv_state: &CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
                Some(p) => p,
                None => return,
            };
            priv_state.quality as c_int
        };
        unsafe { jpeg_set_quality(cinfo, quality, force_baseline) };
    })
}

/// `jpeg_simple_progression(cinfo)` — switch the encoder to the default
/// libjpeg progressive scan script.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_simple_progression(cinfo: *mut c_void) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        c.progressive_mode = 1;
        // A progressive image is lossy. Upstream leaves lossless mode here,
        // and chooses the colorspace again if it does (jcparam.c:488-491).
        let was_lossless: bool = match unsafe { priv_compress_from_ptr(c.master) } {
            Some(priv_state) => {
                priv_state.lossless_point_transform = 0;
                std::mem::take(&mut priv_state.lossless_predictor) != 0
            }
            None => false,
        };
        if was_lossless {
            // SAFETY: the caller's `cinfo`; `c` is not used after this.
            unsafe { jpeg_default_colorspace(cinfo) };
        }
    })
}

/// `jpeg_enable_lossless(cinfo, predictor_selection_value, point_transform)`.
///
/// Switches the encoder to lossless-JPEG (SOF3) mode. Stored in the
/// private state; wired into the encode path at `jpeg_finish_compress`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_enable_lossless(
    cinfo: *mut c_void,
    predictor_selection_value: c_int,
    point_transform: c_int,
) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        // Predictor 1..7; point_transform 0..15 per JPEG spec.
        let p: u8 = predictor_selection_value.clamp(1, 7) as u8;
        let pt: u8 = point_transform.clamp(0, 15) as u8;
        priv_state.lossless_predictor = p;
        priv_state.lossless_point_transform = pt;
    })
}

/// `jpeg_suppress_tables(cinfo, suppress)` — when set, quant and Huffman
/// tables are omitted from the next datastream (caller must have emitted
/// them separately via `jpeg_write_tables`). Stored in private state.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_suppress_tables(cinfo: *mut c_void, suppress: CBoolean) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        priv_state.suppress_tables = suppress != 0;
    })
}

// ---------------------------------------------------------------------------
// C2-4: jpeg_write_marker / m_header / m_byte / write_icc_profile /
// write_tables.
// ---------------------------------------------------------------------------

/// `jpeg_write_marker(cinfo, marker, dataptr, datalen)` —
/// write a complete APPn-style marker in one call. We accumulate the
/// segment in a private list; `jpeg_finish_compress` splices it in
/// directly after the SOI.
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `dataptr` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_write_marker(
    cinfo: *mut c_void,
    marker: c_int,
    dataptr: *const u8,
    datalen: std::os::raw::c_uint,
) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        let len: usize = datalen as usize;
        let data: Vec<u8> = if dataptr.is_null() || len == 0 {
            Vec::new()
        } else {
            // SAFETY: caller-owned slice valid for `datalen` bytes.
            unsafe { std::slice::from_raw_parts(dataptr, len).to_vec() }
        };
        priv_state.pending_markers.push((marker, data));
    })
}

/// `jpeg_write_m_header(cinfo, marker, datalen)` — start a marker that
/// will be filled in byte-by-byte via `jpeg_write_m_byte`. Reserve the
/// slot up front so subsequent `jpeg_write_m_byte` calls know which
/// entry to append to.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_write_m_header(
    cinfo: *mut c_void,
    marker: c_int,
    datalen: std::os::raw::c_uint,
) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        let expected: usize = datalen as usize;
        priv_state
            .pending_markers
            .push((marker, Vec::with_capacity(expected)));
    })
}

/// `jpeg_write_m_byte(cinfo, val)` — append a single byte to the most
/// recently opened marker segment (`jpeg_write_m_header`).
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_write_m_byte(cinfo: *mut c_void, val: c_int) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        if let Some(last) = priv_state.pending_markers.last_mut() {
            last.1.push((val & 0xFF) as u8);
        }
    })
}

/// `jpeg_write_icc_profile(cinfo, icc_data, icc_data_len)` —
/// capture an ICC profile blob; the finish-compress path splits it into
/// APP2 "ICC_PROFILE\0" chunks via `write_app2_icc_inline`.
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `icc_data_ptr` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_write_icc_profile(
    cinfo: *mut c_void,
    icc_data_ptr: *const u8,
    icc_data_len: std::os::raw::c_uint,
) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        if icc_data_ptr.is_null() || icc_data_len == 0 {
            priv_state.icc_profile = None;
            return;
        }
        let len: usize = icc_data_len as usize;
        // SAFETY: caller-owned slice valid for `icc_data_len` bytes.
        let data: Vec<u8> = unsafe { std::slice::from_raw_parts(icc_data_ptr, len).to_vec() };
        priv_state.icc_profile = Some(data);
    })
}

/// `jpeg_write_tables(cinfo)` — write an abbreviated JPEG datastream
/// containing only quantization / Huffman tables (SOI, DQT, DHT, EOI).
/// Applications call this to share table state across multiple images.
///
/// We emit a standard quality-75 baseline table pair, which matches
/// `jpeg_set_defaults(); jpeg_set_quality(75, TRUE); jpeg_write_tables()`.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_write_tables(cinfo: *mut c_void) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return,
        };
        priv_state.tables_only = true;
        // Build a tables-only datastream that matches what upstream
        // `jcmarker.c::write_tables_only` emits:
        //   * Huffman (`arith_code == 0`): SOI + DQT(Tq=0/1) + DHT(DC/AC ×
        //     luma/chroma) + EOI.
        //   * Arithmetic (`arith_code != 0`): SOI + DQT(Tq=0/1) + EOI. No
        //     DHT (upstream skips them for arithmetic) and no DAC (DAC is
        //     emitted later with the scan header for the abbreviated body
        //     stream, not here).
        // Strategy: encode a tiny 16×16 RGB Huffman dummy at 4:2:0 — the
        // resulting DQT segments are identical regardless of entropy mode
        // (quant tables depend only on quality), so we just filter out DHT
        // when arithmetic is requested.
        let arith: bool = c.arith_code != 0;
        let tables_bytes: Vec<u8> = build_tables_only_datastream(priv_state.quality, arith);
        // Push through the destination manager exactly like a full encode.
        if c.dest.is_null() {
            return;
        }
        if let Some(init) = unsafe { (*c.dest).init_destination } {
            unsafe { init(cinfo) };
        }
        let completed: bool = push_bytes_through_dest_mgr(c, priv_state, &tables_bytes);
        drop(tables_bytes);
        if let Err(failure) = finish_dest_flush(priv_state, completed) {
            failure.raise(cinfo);
        }
    })
}

/// Emit a tables-only JPEG datastream at the given quality, matching
/// upstream `jcmarker.c::write_tables_only`:
///
/// * Huffman (`arith == false`): `SOI + DQT(Tq=0/1) + DHT(DC/AC ×
///   luma/chroma) + EOI`.
/// * Arithmetic (`arith == true`): `SOI + DQT(Tq=0/1) + EOI`. No DHT
///   (upstream skips them when `cinfo->arith_code` is set) and no DAC
///   (DAC is emitted later with the scan header for the abbreviated
///   body stream, not as part of the tables-only datastream).
///
/// Strategy: encode a 16×16 RGB Huffman dummy at 4:2:0 so the encoder
/// emits both luma and chroma quantization tables and all four standard
/// Huffman tables, then strip SOF/SOS/scan data. The DQT segments are
/// identical regardless of entropy mode (quant tables depend only on
/// quality), so the same Huffman dummy works for both modes — DHT is
/// just filtered out when `arith` is true. A grayscale-only caller
/// receives extra unused chroma tables — harmless, since downstream
/// abbreviated reads ignore unreferenced indices.
fn build_tables_only_datastream(quality: u8, arith: bool) -> Vec<u8> {
    // Smallest input that still triggers a full color-encode emission
    // of both quantization tables and all four Huffman tables: a single
    // 16×16 (one 4:2:0 MCU) RGB block. Pixel content is irrelevant —
    // tables are derived from quality + Annex K standard tables, not
    // from the data.
    let dummy: Vec<u8> = vec![0u8; 16 * 16 * 3];
    let encoded: Vec<u8> = match libjpeg_turbo_rs::compress(
        &dummy,
        16,
        16,
        PixelFormat::Rgb,
        quality,
        libjpeg_turbo_rs::Subsampling::S420,
    ) {
        Ok(b) => b,
        Err(_) => return vec![0xFF, 0xD8, 0xFF, 0xD9],
    };
    // Walk markers: keep SOI, DQT (0xDB), DHT (0xC4); stop at SOF0 (0xC0)
    // / SOF2 (0xC2). Then append EOI.
    let mut out: Vec<u8> = Vec::with_capacity(256);
    let mut i: usize = 0;
    while i + 1 < encoded.len() {
        if encoded[i] != 0xFF {
            break;
        }
        let code: u8 = encoded[i + 1];
        match code {
            0xD8 => {
                // SOI
                out.push(0xFF);
                out.push(0xD8);
                i += 2;
            }
            // DQT (0xDB) always; DHT (0xC4) only when Huffman. Upstream
            // `write_tables_only` skips DHT for arithmetic-coded
            // compression, and never emits DAC in this datastream
            // (DAC accompanies the scan header, not the tables-only
            // stream).
            0xDB | 0xC4 if code == 0xDB || !arith => {
                if i + 4 > encoded.len() {
                    break;
                }
                let seg_len: usize = ((encoded[i + 2] as usize) << 8) | (encoded[i + 3] as usize);
                let total: usize = 2 + seg_len;
                if i + total > encoded.len() {
                    break;
                }
                out.extend_from_slice(&encoded[i..i + total]);
                i += total;
            }
            0xE0..=0xEF | 0xFE => {
                // APPn / COM — skip over them.
                if i + 4 > encoded.len() {
                    break;
                }
                let seg_len: usize = ((encoded[i + 2] as usize) << 8) | (encoded[i + 3] as usize);
                i += 2 + seg_len;
            }
            0xDA => {
                // SOS — actual end of the table-bearing region. Tables are
                // valid only up to here.
                break;
            }
            0xC0..=0xC3 => {
                // SOF — skip the frame header. JPEG file order is
                // SOI → APP/COM → DQT → SOF → DHT → SOS, so DHT segments
                // arrive *after* SOF. If we broke here we would lose the
                // Huffman tables.
                if i + 4 > encoded.len() {
                    break;
                }
                let seg_len: usize = ((encoded[i + 2] as usize) << 8) | (encoded[i + 3] as usize);
                i += 2 + seg_len;
            }
            _ => {
                // Unknown marker: skip length-prefixed bytes.
                if i + 4 > encoded.len() {
                    break;
                }
                let seg_len: usize = ((encoded[i + 2] as usize) << 8) | (encoded[i + 3] as usize);
                i += 2 + seg_len;
            }
        }
    }
    out.push(0xFF);
    out.push(0xD9); // EOI
    out
}

// ---------------------------------------------------------------------------
// C2-5: jpeg12_write_scanlines / jpeg16_write_scanlines /
// jpeg_write_coefficients / jpeg_resync_to_restart / jcopy_block_row /
// jdiv_round_up.
// ---------------------------------------------------------------------------

/// `jpeg12_write_scanlines(cinfo, scanlines, num_lines) -> JDIMENSION`.
///
/// 12-bit variant: samples are `u16` (zero-extended 12-bit values).
/// Internally we accumulate into `pixels_u16`; the finish-compress path
/// can later dispatch to `compress_12bit` for 12-bit-precision output.
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `scanlines` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg12_write_scanlines(
    cinfo: *mut c_void,
    scanlines: *mut *mut u16,
    num_lines: JDimension,
) -> JDimension {
    crate::unwind_guard!(raise cinfo, 0, {
        write_scanlines_highprec(cinfo, scanlines, num_lines, /*precision=*/ 12)
    })
}

/// `jpeg16_write_scanlines(cinfo, scanlines, num_lines) -> JDIMENSION`.
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `scanlines` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg16_write_scanlines(
    cinfo: *mut c_void,
    scanlines: *mut *mut u16,
    num_lines: JDimension,
) -> JDimension {
    crate::unwind_guard!(raise cinfo, 0, {
        write_scanlines_highprec(cinfo, scanlines, num_lines, /*precision=*/ 16)
    })
}

// ---------------------------------------------------------------------------
// Raw-data encode entry points (P0-3 follow-on).
//
// `jpeg_write_raw_data` / `jpeg12_write_raw_data` accept pre-downsampled
// component planes from the caller, bypassing color conversion and chroma
// downsampling. Counterpart to `jpeg_read_raw_data` on the decode side.
//
// Design: buffered accumulation mirroring the read-side lazy materialisation
// used by `jpeg_read_raw_data`.  Each call appends one iMCU row of
// per-component rows into `CompressPrivate::raw_plane_buffers`.  After the
// final call the caller invokes `jpeg_finish_compress`, which passes the
// complete accumulated planes to `libjpeg_turbo_rs::compress_raw` and pushes
// the encoded JPEG through the destination manager.
//
// Scope: 8-bit baseline only.  `jpeg12_write_raw_data` sets a JERR_NOTIMPL
// error message and returns 0; lossless raw-data is likewise out of scope.
// ---------------------------------------------------------------------------

/// `jpeg_write_raw_data(cinfo, data, num_lines) -> JDIMENSION`.
///
/// Accepts one iMCU row of pre-downsampled component data.  On the first call
/// the per-component plane buffers are allocated based on the image dimensions
/// and sampling factors read from `cinfo`.  Subsequent calls append rows.
///
/// Returns `max_v_samp_factor * DCTSIZE` (= lines consumed) on success, or 0
/// on error (state set in `last_error`).
///
/// # Limitations
/// - 8-bit (data_precision == 8) baseline only.
/// - Lossless and 12-bit raw-data are out of scope for this entry point.
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `data` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_write_raw_data(
    cinfo: *mut c_void,
    data: *mut *mut *mut u8,
    num_lines: JDimension,
) -> JDimension {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return 0,
        };

        // Only 8-bit supported; 12/16-bit callers should use jpeg12_write_raw_data.
        if c.data_precision != 8 {
            priv_state.last_error = CString::new(
                "jpeg_write_raw_data: JERR_BAD_PRECISION (only data_precision=8 supported)",
            )
            .unwrap_or_default();
            // P4-100: the message already named this code; it never reached
            // `error_exit`, so a C consumer saw only a FALSE/0 return.
            invoke_error_exit(cinfo, JERR_BAD_PRECISION);
            return 0;
        }
        if priv_state.lossless_predictor != 0 {
            // jcapistd.c:162. Lossless mode has no subsampled data.
            invoke_error_exit(cinfo, JERR_NOTIMPL);
            return 0;
        }

        // Must be in RAW_OK state (set by jpeg_start_compress when raw_data_in=1).
        if c.global_state != CSTATE_RAW_OK {
            priv_state.last_error =
                CString::new("jpeg_write_raw_data: JERR_BAD_STATE (call jpeg_start_compress first with raw_data_in=TRUE)")
                    .unwrap_or_default();
            // P4-100: the message already named this code; it never reached
            // `error_exit`, so a C consumer saw only a FALSE/0 return.
            invoke_error_exit(cinfo, JERR_BAD_STATE);
            return 0;
        }

        let max_vsf: usize = c.max_v_samp_factor.max(1) as usize;
        let dct_size: usize = c.min_DCT_v_scaled_size.max(8) as usize;
        let lines_per_imcu: JDimension = (max_vsf * dct_size) as JDimension;

        // Validate caller supplied enough rows.
        if num_lines < lines_per_imcu {
            priv_state.last_error = CString::new(format!(
                "jpeg_write_raw_data: JERR_BUFFER_SIZE (num_lines={num_lines} < lines_per_iMCU={lines_per_imcu})"
            ))
            .unwrap_or_default();
            // P4-100: the message already named this code; it never reached
            // `error_exit`, so a C consumer saw only a FALSE/0 return.
            invoke_error_exit(cinfo, JERR_BUFFER_SIZE);
            return 0;
        }

        let num_components: usize = c.num_components.max(0) as usize;
        if num_components == 0 || data.is_null() {
            return 0;
        }

        // On first call, allocate the per-component plane buffers.
        if priv_state.raw_plane_buffers.is_empty() {
            let image_width: usize = c.image_width as usize;
            let image_height: usize = c.image_height as usize;
            let max_hsf: usize = c.max_h_samp_factor.max(1) as usize;

            priv_state.raw_plane_buffers = Vec::with_capacity(num_components);
            priv_state.raw_rows_filled = Vec::with_capacity(num_components);
            priv_state.raw_plane_widths = Vec::with_capacity(num_components);
            priv_state.raw_plane_heights = Vec::with_capacity(num_components);

            for comp_idx in 0..num_components {
                let (h_samp, v_samp): (c_int, c_int) = component_sampling(c, comp_idx);
                let (h_samp, v_samp): (usize, usize) =
                    (h_samp.max(1) as usize, v_samp.max(1) as usize);

                // MCU-aligned plane width: ceil(image_width * h_samp / max_hsf),
                // rounded up to the next multiple of dct_size.
                let dct_h: usize = c.min_DCT_h_scaled_size.max(8) as usize;
                let raw_w: usize = (image_width * h_samp).div_ceil(max_hsf).div_ceil(dct_h) * dct_h;
                // MCU-aligned plane height: ceil(image_height * v_samp / max_vsf),
                // rounded up to dct_size.
                let raw_h: usize =
                    (image_height * v_samp).div_ceil(max_vsf).div_ceil(dct_size) * dct_size;

                priv_state.raw_plane_buffers.push(vec![0u8; raw_w * raw_h]);
                priv_state.raw_rows_filled.push(0);
                priv_state.raw_plane_widths.push(raw_w);
                priv_state.raw_plane_heights.push(raw_h);
            }
        }

        // For each component copy comp_v_samp_factor * dct_size rows from the
        // caller's JSAMPIMAGE data[comp][row_idx] into the plane buffer.
        for comp_idx in 0..num_components {
            let (h_samp, v_samp): (c_int, c_int) = component_sampling(c, comp_idx);
            let (h_samp, v_samp): (usize, usize) = (h_samp.max(1) as usize, v_samp.max(1) as usize);
            let max_hsf: usize = c.max_h_samp_factor.max(1) as usize;
            let rows_this_imcu: usize = v_samp * dct_size;
            let plane_width: usize = priv_state.raw_plane_widths[comp_idx];
            let plane_height: usize = priv_state.raw_plane_heights[comp_idx];
            let already_filled: usize = priv_state.raw_rows_filled[comp_idx];

            // Derive the actual sample width for this component (caller's row
            // stride may be wider but we only copy meaningful pixels).
            let image_width: usize = c.image_width as usize;
            let comp_width: usize = (image_width * h_samp).div_ceil(max_hsf);

            // SAFETY: `data` is a JSAMPIMAGE — pointer to `num_components` entries,
            // each entry is a `JSAMPARRAY` (array of row pointers for this component).
            let comp_array: *mut *mut u8 = unsafe { *data.add(comp_idx) };
            if comp_array.is_null() {
                continue;
            }

            for row_in_imcu in 0..rows_this_imcu {
                let dest_row: usize = already_filled + row_in_imcu;
                if dest_row >= plane_height {
                    // Past the MCU-aligned height — discard padding rows.
                    break;
                }
                let src_row_ptr: *const u8 = unsafe { *comp_array.add(row_in_imcu) as *const u8 };
                if src_row_ptr.is_null() {
                    continue;
                }
                let dst_offset: usize = dest_row * plane_width;
                let copy_bytes: usize = comp_width.min(plane_width);
                // SAFETY: src_row_ptr points to `comp_width` valid samples
                // provided by the caller; dst slice is within our allocation.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_row_ptr,
                        priv_state.raw_plane_buffers[comp_idx]
                            .as_mut_ptr()
                            .add(dst_offset),
                        copy_bytes,
                    );
                }
            }

            priv_state.raw_rows_filled[comp_idx] += rows_this_imcu;
        }

        // Advance output scanline by the luma rows consumed this iMCU row.
        c.next_scanline = (c.next_scanline + lines_per_imcu).min(c.image_height);
        lines_per_imcu
    })
}

/// Invoke `libjpeg_turbo_rs::compress_raw` over the raw planes accumulated by
/// `jpeg_write_raw_data` calls and push the result through the destination
/// manager.  Called from `jpeg_finish_compress` on the `raw_data_in` path.
fn run_raw_encoder_and_flush(
    c: &mut JpegCompressPublic,
    priv_state: &mut CompressPrivate,
) -> Result<(), ClassicRaise> {
    let image_width: usize = c.image_width as usize;
    let image_height: usize = c.image_height as usize;
    if image_width == 0 || image_height == 0 {
        return Err(ENCODE_FAILED);
    }
    if priv_state.raw_plane_buffers.is_empty() {
        priv_state.last_error = CString::new(
            "jpeg_finish_compress: no raw planes accumulated (jpeg_write_raw_data was not called)",
        )
        .unwrap_or_default();
        return Err(ENCODE_FAILED);
    }

    let num_components: usize = priv_state.raw_plane_buffers.len();
    let subsampling: libjpeg_turbo_rs::Subsampling = priv_state.subsampling;

    // `compress_raw` requires exact logical plane dimensions, not the
    // MCU-aligned buffer dimensions stored in `raw_plane_widths/heights`.
    // Derive logical dimensions the same way `compress_raw` validates them:
    //   luma  = image_width × image_height
    //   chroma = ceil(image_width / h_samp) × ceil(image_height / v_samp)
    // The plane buffers are wider/taller but contain the correct pixel data
    // in the top-left logical region; `compress_raw` only reads within the
    // declared dimensions, so passing a buffer with stride == raw_plane_width
    // and logical_width <= raw_plane_width is safe (extra columns are never
    // accessed for the row range 0..logical_height).
    let (h_samp_u8, v_samp_u8): (u8, u8) = subsampling.sampling_factors();
    let (h_samp_factor, v_samp_factor): (usize, usize) = (h_samp_u8 as usize, v_samp_u8 as usize);
    let logical_plane_widths: Vec<usize> = (0..num_components)
        .map(|i| {
            if i == 0 || num_components == 1 {
                image_width
            } else {
                image_width.div_ceil(h_samp_factor)
            }
        })
        .collect();
    let logical_plane_heights: Vec<usize> = (0..num_components)
        .map(|i| {
            if i == 0 || num_components == 1 {
                image_height
            } else {
                image_height.div_ceil(v_samp_factor)
            }
        })
        .collect();

    // `compress_raw` requires stride == logical_width for each plane.
    // For non-MCU-aligned images the buffer stride (`raw_plane_width`) is
    // wider than the logical width, so compact each plane into a tightly-
    // packed `logical_width × logical_height` copy before calling.
    // When stride already matches logical width the copy is avoided.
    let compact_planes: Vec<Vec<u8>> = (0..num_components)
        .map(|comp_idx| {
            let raw_w: usize = priv_state.raw_plane_widths[comp_idx];
            let logical_w: usize = logical_plane_widths[comp_idx];
            let logical_h: usize = logical_plane_heights[comp_idx];
            let buf: &[u8] = &priv_state.raw_plane_buffers[comp_idx];

            if raw_w == logical_w {
                // Zero-copy path: first `logical_w * logical_h` bytes are
                // already densely packed.
                let needed: usize = logical_w * logical_h;
                buf[..needed.min(buf.len())].to_vec()
            } else {
                // Compact: extract the logical sub-region row by row.
                let mut compact: Vec<u8> = Vec::with_capacity(logical_w * logical_h);
                for row in 0..logical_h {
                    let row_start: usize = row * raw_w;
                    let row_end: usize = row_start + logical_w;
                    if row_end <= buf.len() {
                        compact.extend_from_slice(&buf[row_start..row_end]);
                    } else {
                        // Partial / missing row — zero-pad.
                        let avail: usize = buf.len().saturating_sub(row_start);
                        compact.extend_from_slice(&buf[row_start..row_start + avail]);
                        compact.resize(compact.len() + (logical_w - avail), 0);
                    }
                }
                compact
            }
        })
        .collect();

    let planes: Vec<&[u8]> = compact_planes.iter().map(|v| v.as_slice()).collect();

    // Encode + push live in this scope so all heap-owning locals
    // (`compact_planes`, `planes`, `encoded`, `with_markers`) are
    // dropped before the flush is judged; `jpeg_finish_compress` raises
    // any failure after this helper returns, and that may `longjmp`.
    let push_status: Option<bool> = (|| -> Option<bool> {
        let result: Result<Vec<u8>, _> = libjpeg_turbo_rs::compress_raw(
            &planes,
            &logical_plane_widths,
            &logical_plane_heights,
            image_width,
            image_height,
            priv_state.quality,
            subsampling,
        );

        let encoded: Vec<u8> = match result {
            Ok(b) => b,
            Err(e) => {
                priv_state.last_error =
                    CString::new(format!("jpeg_finish_compress (raw): {e}")).unwrap_or_default();
                return None;
            }
        };

        let with_markers: Vec<u8> =
            if priv_state.pending_markers.is_empty() && priv_state.icc_profile.is_none() {
                encoded
            } else {
                let injected = inject_markers_after_soi(&encoded, priv_state);
                drop(encoded);
                injected
            };

        let ok = push_bytes_through_dest_mgr(c, priv_state, &with_markers);
        drop(with_markers);
        Some(ok)
    })();
    drop(planes);
    drop(compact_planes);
    drop(logical_plane_heights);
    drop(logical_plane_widths);

    match push_status {
        None => Err(ENCODE_FAILED),
        Some(completed) => finish_dest_flush(priv_state, completed),
    }
}

/// 12-bit counterpart to `run_raw_encoder_and_flush`. Invokes
/// `libjpeg_turbo_rs::compress_raw_12` over the i16 planes accumulated
/// by `jpeg12_write_raw_data` calls and pushes the resulting JPEG bytes
/// through the destination manager. Called from `jpeg_finish_compress`
/// when `c.data_precision == 12` and `c.raw_data_in != 0`.
fn run_raw_encoder_12_and_flush(
    c: &mut JpegCompressPublic,
    priv_state: &mut CompressPrivate,
) -> Result<(), ClassicRaise> {
    let image_width: usize = c.image_width as usize;
    let image_height: usize = c.image_height as usize;
    if image_width == 0 || image_height == 0 {
        return Err(ENCODE_FAILED);
    }
    if priv_state.raw_plane_buffers_12.is_empty() {
        priv_state.last_error = CString::new(
            "jpeg_finish_compress: no raw planes accumulated (jpeg12_write_raw_data was not called)",
        )
        .unwrap_or_default();
        return Err(ENCODE_FAILED);
    }

    let num_components: usize = priv_state.raw_plane_buffers_12.len();
    let subsampling: libjpeg_turbo_rs::Subsampling = priv_state.subsampling;

    // Logical (image-content) plane dimensions per the same rules
    // `compress_raw_12` validates: luma at full image size, chroma
    // ceil-divided by sampling factors. Plane buffers are MCU-aligned
    // (wider/taller); the logical region is a top-left subrectangle.
    let (h_samp_u8, v_samp_u8): (u8, u8) = subsampling.sampling_factors();
    let (h_samp_factor, v_samp_factor): (usize, usize) = (h_samp_u8 as usize, v_samp_u8 as usize);
    let logical_plane_widths: Vec<usize> = (0..num_components)
        .map(|i| {
            if i == 0 || num_components == 1 {
                image_width
            } else {
                image_width.div_ceil(h_samp_factor)
            }
        })
        .collect();
    let logical_plane_heights: Vec<usize> = (0..num_components)
        .map(|i| {
            if i == 0 || num_components == 1 {
                image_height
            } else {
                image_height.div_ceil(v_samp_factor)
            }
        })
        .collect();

    // `compress_raw_12` requires stride == logical_width per plane.
    // Compact each MCU-aligned i16 plane into a tightly-packed
    // `logical_width × logical_height` copy when needed.
    let compact_planes: Vec<Vec<i16>> = (0..num_components)
        .map(|comp_idx| {
            let raw_w: usize = priv_state.raw_plane_widths[comp_idx];
            let logical_w: usize = logical_plane_widths[comp_idx];
            let logical_h: usize = logical_plane_heights[comp_idx];
            let buf: &[i16] = &priv_state.raw_plane_buffers_12[comp_idx];

            if raw_w == logical_w {
                let needed: usize = logical_w * logical_h;
                buf[..needed.min(buf.len())].to_vec()
            } else {
                let mut compact: Vec<i16> = Vec::with_capacity(logical_w * logical_h);
                for row in 0..logical_h {
                    let row_start: usize = row * raw_w;
                    let row_end: usize = row_start + logical_w;
                    if row_end <= buf.len() {
                        compact.extend_from_slice(&buf[row_start..row_end]);
                    } else {
                        let avail: usize = buf.len().saturating_sub(row_start);
                        compact.extend_from_slice(&buf[row_start..row_start + avail]);
                        compact.resize(compact.len() + (logical_w - avail), 0);
                    }
                }
                compact
            }
        })
        .collect();

    let planes: Vec<&[i16]> = compact_planes.iter().map(|v| v.as_slice()).collect();

    // Encode + push live in this scope so all heap-owning locals are
    // dropped before the flush is judged; `jpeg_finish_compress` raises
    // any failure after this helper returns, and that may longjmp.
    let push_status: Option<bool> = (|| -> Option<bool> {
        let result: Result<Vec<u8>, _> = libjpeg_turbo_rs::raw_data_12::compress_raw_12(
            &planes,
            &logical_plane_widths,
            &logical_plane_heights,
            image_width,
            image_height,
            priv_state.quality,
            subsampling,
        );

        let encoded: Vec<u8> = match result {
            Ok(b) => b,
            Err(e) => {
                priv_state.last_error =
                    CString::new(format!("jpeg_finish_compress (raw 12-bit): {e}"))
                        .unwrap_or_default();
                return None;
            }
        };

        let with_markers: Vec<u8> =
            if priv_state.pending_markers.is_empty() && priv_state.icc_profile.is_none() {
                encoded
            } else {
                let injected = inject_markers_after_soi(&encoded, priv_state);
                drop(encoded);
                injected
            };

        let ok = push_bytes_through_dest_mgr(c, priv_state, &with_markers);
        drop(with_markers);
        Some(ok)
    })();
    drop(planes);
    drop(compact_planes);
    drop(logical_plane_heights);
    drop(logical_plane_widths);

    match push_status {
        None => Err(ENCODE_FAILED),
        Some(completed) => finish_dest_flush(priv_state, completed),
    }
}

/// `jpeg12_write_raw_data(cinfo, data, num_lines) -> JDIMENSION`.
///
/// 12-bit counterpart to `jpeg_write_raw_data` (libjpeg.txt §15). The
/// caller supplies one iMCU row of 12-bit samples per component as a
/// `*mut *mut *mut i16` (`JSAMPIMAGE16` analogue): outer pointer indexes
/// `num_components` entries; each entry is an array of row pointers
/// (`v_samp_factor * DCTSIZE` rows for that component); each row is a
/// stride of i16 samples in the range 0..4095. The shim copies the
/// rows into per-component plane buffers held in
/// `CompressPrivate::raw_plane_buffers_12`; on `jpeg_finish_compress`
/// the buffers are flushed through `libjpeg_turbo_rs::compress_raw_12`.
///
/// State precondition: `c.global_state == CSTATE_RAW_OK` (set by
/// `jpeg_start_compress` when `c.raw_data_in == TRUE`) and
/// `c.data_precision == 12`. Returns 0 on a precondition or buffer-size
/// mismatch (after populating `priv_state.last_error`); returns
/// `lines_per_iMCU` on success.
///
/// # Safety
///
/// C ABI entry point. `cinfo`, `data` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg12_write_raw_data(
    cinfo: *mut c_void,
    data: *mut *mut *mut i16,
    num_lines: JDimension,
) -> JDimension {
    crate::unwind_guard!(raise cinfo, 0, {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return 0,
        };
        let priv_ptr: *mut c_void = c.master;
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
            Some(p) => p,
            None => return 0,
        };

        // 12-bit gate: only `data_precision == 12` reaches this entry point;
        // 8/16-bit callers should use `jpeg_write_raw_data` /
        // `jpeg16_write_raw_data` (the latter is not implemented here).
        if c.data_precision != 12 {
            priv_state.last_error = CString::new(format!(
                "jpeg12_write_raw_data: JERR_BAD_PRECISION (data_precision={} not 12)",
                c.data_precision
            ))
            .unwrap_or_default();
            // P4-100: the message already named this code; it never reached
            // `error_exit`, so a C consumer saw only a FALSE/0 return.
            invoke_error_exit(cinfo, JERR_BAD_PRECISION);
            return 0;
        }
        if priv_state.lossless_predictor != 0 {
            // jcapistd.c:162. Lossless mode has no subsampled data.
            invoke_error_exit(cinfo, JERR_NOTIMPL);
            return 0;
        }

        // Must be in RAW_OK state (set by jpeg_start_compress when raw_data_in=1).
        if c.global_state != CSTATE_RAW_OK {
            priv_state.last_error =
                CString::new("jpeg12_write_raw_data: JERR_BAD_STATE (call jpeg_start_compress first with raw_data_in=TRUE)")
                    .unwrap_or_default();
            // P4-100: the message already named this code; it never reached
            // `error_exit`, so a C consumer saw only a FALSE/0 return.
            invoke_error_exit(cinfo, JERR_BAD_STATE);
            return 0;
        }

        let max_vsf: usize = c.max_v_samp_factor.max(1) as usize;
        let dct_size: usize = c.min_DCT_v_scaled_size.max(8) as usize;
        let lines_per_imcu: JDimension = (max_vsf * dct_size) as JDimension;

        if num_lines < lines_per_imcu {
            priv_state.last_error = CString::new(format!(
                "jpeg12_write_raw_data: JERR_BUFFER_SIZE (num_lines={num_lines} < lines_per_iMCU={lines_per_imcu})"
            ))
            .unwrap_or_default();
            // P4-100: the message already named this code; it never reached
            // `error_exit`, so a C consumer saw only a FALSE/0 return.
            invoke_error_exit(cinfo, JERR_BUFFER_SIZE);
            return 0;
        }

        let num_components: usize = c.num_components.max(0) as usize;
        if num_components == 0 || data.is_null() {
            return 0;
        }

        // On first call, allocate the per-component plane buffers (i16
        // storage). `raw_rows_filled` / `raw_plane_widths` /
        // `raw_plane_heights` are shared with the 8-bit accumulator, so
        // populate them on the same allocation step.
        if priv_state.raw_plane_buffers_12.is_empty() {
            let image_width: usize = c.image_width as usize;
            let image_height: usize = c.image_height as usize;
            let max_hsf: usize = c.max_h_samp_factor.max(1) as usize;

            priv_state.raw_plane_buffers_12 = Vec::with_capacity(num_components);
            priv_state.raw_rows_filled = Vec::with_capacity(num_components);
            priv_state.raw_plane_widths = Vec::with_capacity(num_components);
            priv_state.raw_plane_heights = Vec::with_capacity(num_components);

            for comp_idx in 0..num_components {
                let (h_samp, v_samp): (c_int, c_int) = component_sampling(c, comp_idx);
                let (h_samp, v_samp): (usize, usize) =
                    (h_samp.max(1) as usize, v_samp.max(1) as usize);

                let dct_h: usize = c.min_DCT_h_scaled_size.max(8) as usize;
                let raw_w: usize = (image_width * h_samp).div_ceil(max_hsf).div_ceil(dct_h) * dct_h;
                let raw_h: usize =
                    (image_height * v_samp).div_ceil(max_vsf).div_ceil(dct_size) * dct_size;

                priv_state
                    .raw_plane_buffers_12
                    .push(vec![0i16; raw_w * raw_h]);
                priv_state.raw_rows_filled.push(0);
                priv_state.raw_plane_widths.push(raw_w);
                priv_state.raw_plane_heights.push(raw_h);
            }
        }

        // Copy `v_samp * dct_size` rows per component from caller's
        // `*mut *mut *mut i16` into the i16 plane buffer.
        for comp_idx in 0..num_components {
            let (h_samp, v_samp): (c_int, c_int) = component_sampling(c, comp_idx);
            let (h_samp, v_samp): (usize, usize) = (h_samp.max(1) as usize, v_samp.max(1) as usize);
            let max_hsf: usize = c.max_h_samp_factor.max(1) as usize;
            let rows_this_imcu: usize = v_samp * dct_size;
            let plane_width: usize = priv_state.raw_plane_widths[comp_idx];
            let plane_height: usize = priv_state.raw_plane_heights[comp_idx];
            let already_filled: usize = priv_state.raw_rows_filled[comp_idx];

            let image_width: usize = c.image_width as usize;
            let comp_width: usize = (image_width * h_samp).div_ceil(max_hsf);

            // SAFETY: `data` is a JSAMPIMAGE16 — pointer to `num_components`
            // entries, each entry is an array of row pointers for that
            // component. Caller asserts the per-component array carries at
            // least `rows_this_imcu` row pointers and each row carries at
            // least `comp_width` valid i16 samples.
            let comp_array: *mut *mut i16 = unsafe { *data.add(comp_idx) };
            if comp_array.is_null() {
                continue;
            }

            for row_in_imcu in 0..rows_this_imcu {
                let dest_row: usize = already_filled + row_in_imcu;
                if dest_row >= plane_height {
                    break;
                }
                let src_row_ptr: *const i16 = unsafe { *comp_array.add(row_in_imcu) as *const i16 };
                if src_row_ptr.is_null() {
                    continue;
                }
                let dst_offset: usize = dest_row * plane_width;
                let copy_samples: usize = comp_width.min(plane_width);
                // SAFETY: src_row_ptr points to `comp_width` valid i16s;
                // dst slice is within our allocation. `copy_nonoverlapping`
                // takes a count in *items*, not bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src_row_ptr,
                        priv_state.raw_plane_buffers_12[comp_idx]
                            .as_mut_ptr()
                            .add(dst_offset),
                        copy_samples,
                    );
                }
            }

            priv_state.raw_rows_filled[comp_idx] += rows_this_imcu;
        }

        c.next_scanline = (c.next_scanline + lines_per_imcu).min(c.image_height);
        lines_per_imcu
    })
}

/// `jpeg_set_linear_quality(cinfo, scale_factor, force_baseline)`.
///
/// Applies a linear quality scale factor to the default quant tables,
/// where `scale_factor=100` is "1.0×". Upstream applies the factor
/// directly — `q = (basic_table[i] * scale_factor + 50) / 100`,
/// clamped — so two consecutive scale factors (e.g. 99 vs 100)
/// produce slightly different quant tables.
///
/// Our high-level Rust encoder API takes `quality: u8` (1..100) and
/// applies the same standard nonlinear UI scaling that
/// `jpeg_quality_scaling` produces. Going through a quality round-trip
/// quantises the input scale factor to whichever UI step it lands
/// nearest, which is detectably wrong for callers that pass arbitrary
/// integers. So instead we drive `jpeg_add_quant_table` directly with
/// the standard tables (matching the layout `jpeg_default_qtables`
/// installs upstream) so the registered factor is preserved exactly,
/// and only fall back to `jpeg_set_quality(50)` semantics when the
/// caller asks for `scale_factor == 100` (the "use defaults
/// unscaled" case where both paths agree).
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_set_linear_quality(
    cinfo: *mut c_void,
    scale_factor: c_int,
    force_baseline: CBoolean,
) {
    crate::unwind_guard!(raise cinfo, (), {
        // Standard luminance and chrominance quant tables, in zig-zag order
        // (matches `references/libjpeg-turbo/src/jcparam.c`'s
        // `std_luminance_quant_tbl[]` and `std_chrominance_quant_tbl[]`,
        // re-shuffled into zig-zag order via `jpeg_zigzag_order`).
        const STD_LUM: [u32; 64] = [
            16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16, 19, 24, 40, 26, 24, 22, 22, 24, 49,
            35, 37, 29, 40, 58, 51, 61, 60, 57, 51, 56, 55, 64, 72, 92, 78, 64, 68, 87, 69, 55, 56,
            80, 109, 81, 87, 95, 98, 103, 104, 103, 62, 77, 113, 121, 112, 100, 120, 92, 101, 103,
            99,
        ];
        const STD_CHROM: [u32; 64] = [
            17, 18, 18, 24, 21, 24, 47, 26, 26, 47, 99, 66, 56, 66, 99, 99, 99, 99, 99, 99, 99, 99,
            99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
            99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
        ];

        let scale: c_int = scale_factor.max(1);
        // Slot 0 = luminance, slot 1 = chrominance (matches upstream
        // `jpeg_default_qtables`).
        unsafe { jpeg_add_quant_table(cinfo, 0, STD_LUM.as_ptr(), scale, force_baseline) };
        unsafe { jpeg_add_quant_table(cinfo, 1, STD_CHROM.as_ptr(), scale, force_baseline) };
    })
}

fn write_scanlines_highprec(
    cinfo: *mut c_void,
    scanlines: *mut *mut u16,
    num_lines: JDimension,
    precision: u8,
) -> JDimension {
    let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
        Some(c) => c,
        None => return 0,
    };
    let priv_ptr: *mut c_void = c.master;
    let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(priv_ptr) } {
        Some(p) => p,
        None => return 0,
    };
    if scanlines.is_null() || num_lines == 0 {
        return 0;
    }
    let input_components: usize = c.input_components.max(1) as usize;
    let width: usize = c.image_width as usize;
    let height: usize = c.image_height as usize;
    // Checked: `row_samples` is both a per-row copy length and, times
    // `height`, the size of the high-precision staging buffer (P4-139
    // criterion 3).
    let row_samples: usize = match checked_samples_per_row(width, input_components) {
        Some(samples) => samples,
        None => {
            invoke_error_exit(cinfo, JERR_WIDTH_OVERFLOW);
            return 0;
        }
    };
    // First call: allocate the u16 buffer and release the u8 buffer.
    if priv_state.pixels_u16.is_empty() {
        let total_samples: usize =
            match checked_staging_span(row_samples, height, core::mem::size_of::<u16>()) {
                Some(bytes) => bytes / core::mem::size_of::<u16>(),
                None => {
                    invoke_error_exit_parm(cinfo, JERR_OUT_OF_MEMORY, OOM_CASE_ALLOC_TOO_LARGE);
                    return 0;
                }
            };
        priv_state.pixels_u16 = vec![0u16; total_samples];
        priv_state.pixels_u8.clear();
        priv_state.precision = precision;
    }
    let total_rows: JDimension = c.image_height;
    let remaining: JDimension = total_rows.saturating_sub(c.next_scanline);
    let to_copy: JDimension = std::cmp::min(num_lines, remaining);
    if to_copy == 0 {
        return 0;
    }
    // SAFETY: caller guarantees `scanlines` has `num_lines` row pointers,
    // each referencing `row_samples` u16 samples.
    for i in 0..(to_copy as usize) {
        let row_ptr: *const u16 = unsafe { *scanlines.add(i) } as *const u16;
        if row_ptr.is_null() {
            break;
        }
        let dst_offset: usize = (c.next_scanline as usize + i) * row_samples;
        let dst: &mut [u16] = &mut priv_state.pixels_u16[dst_offset..dst_offset + row_samples];
        unsafe {
            std::ptr::copy_nonoverlapping(row_ptr, dst.as_mut_ptr(), row_samples);
        }
    }
    c.next_scanline += to_copy;
    to_copy
}

/// `jpeg_write_coefficients(cinfo, coef_arrays)`.
///
/// Stashes `coef_arrays` (the opaque handle returned from
/// `jpeg_read_coefficients` on the source cinfo) onto this compress
/// state and transitions to `CSTATE_WRCOEFS`. The actual JPEG datastream
/// is emitted by the matching `jpeg_finish_compress` call so that
/// callers can still inject markers (`jpeg_write_marker`,
/// `jpeg_write_icc_profile`) between the two — matching the libjpeg
/// jpegtran flow.
///
/// # Safety
///
/// C ABI entry point. `cinfo` and `coef_arrays` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract).
///
/// Beyond that, `coef_arrays` must be the value returned by a prior
/// `jpeg_read_coefficients` call against this shim. The pointer is owned
/// by the source `j_decompress_ptr`'s private state and stays valid
/// until that decompress cinfo is destroyed — callers must keep the
/// source alive across the matching `jpeg_finish_compress`.
#[no_mangle]
pub unsafe extern "C" fn jpeg_write_coefficients(cinfo: *mut c_void, coef_arrays: *mut c_void) {
    crate::unwind_guard!(raise cinfo, (), {
        let c: &mut JpegCompressPublic = match unsafe { cinfo_compress_mut(cinfo) } {
            Some(c) => c,
            None => return,
        };
        let priv_state: &mut CompressPrivate = match unsafe { priv_compress_from_ptr(c.master) } {
            Some(p) => p,
            None => return,
        };
        if coef_arrays.is_null() {
            priv_state.last_error =
                CString::new("jpeg_write_coefficients: coef_arrays is NULL").unwrap_or_default();
            return;
        }
        if refuse_component_count(cinfo, c.num_components) {
            return;
        }
        if let Some(refusal) = refused_sampling(c, false) {
            refusal.raise(cinfo);
            return;
        }
        priv_state.pending_coef_arrays = coef_arrays as *const c_void;
        priv_state.have_started = true;
        c.global_state = CSTATE_WRCOEFS;

        // Upstream runs `initial_setup` here too (`transencode_master_selection`
        // and `jinit_c_master_control`). Without the sizes of the components
        // transupp's `do_rot_90` and its siblings see arrays without rows, and
        // fill none.
        //
        // `jpeg_width` / `jpeg_height` are those of the image after transupp's
        // transform, if they are set. Otherwise `image_width` / `image_height`
        // are: its `transpose_critical_parameters` swaps those.
        let size: (JDimension, JDimension) = (
            if c.jpeg_width != 0 {
                c.jpeg_width
            } else {
                c.image_width
            },
            if c.jpeg_height != 0 {
                c.jpeg_height
            } else {
                c.image_height
            },
        );
        publish_component_sizes(c, size, DCTSIZE as c_int);

        // Kick init_destination once so the staging buffer is live by the
        // time finish_compress streams bytes through it. Matches the libjpeg
        // pattern where `jpeg_write_coefficients` finishes the destination
        // setup that `jpeg_start_compress` would otherwise do.
        if !c.dest.is_null() {
            let init_fn: Option<unsafe extern "C" fn(*mut c_void)> =
                unsafe { (*c.dest).init_destination };
            if let Some(f) = init_fn {
                unsafe { f(cinfo) };
            }
        }
    })
}

/// Read coefficient blocks out of a foreign `jvirt_barray_ptr*` array
/// (the destination workspace allocated by `jtransform_adjust_parameters`)
/// and assemble them into a `JpegCoefficients` ready for re-encoding.
///
/// The returned coefficients carry only the fields the encoder reads
/// (dimensions, components, quant tables, restart, density) plus the
/// JFIF/Adobe classification inputs derived from the destination cinfo's
/// `write_JFIF_header` / `write_Adobe_marker` / `jpeg_color_space` — see
/// the comment at the derivation site below. Any source APP14 transupp
/// wanted to preserve has already been queued onto `pending_markers` via
/// `jcopy_markers_execute → jpeg_write_marker`.
fn materialize_foreign_coef_arrays(
    c: &JpegCompressPublic,
    handle: *const c_void,
) -> Result<libjpeg_turbo_rs::JpegCoefficients, String> {
    if c.num_components <= 0 {
        return Err("jpeg_finish_compress: dst cinfo has num_components <= 0; \
             call jpeg_copy_critical_parameters before jpeg_write_coefficients"
            .to_string());
    }
    // `jpeg_write_coefficients` refused this too, but the count is the
    // application's to change since.
    let n: usize = c.num_components as usize;
    if n > MAX_COMPS_IN_SCAN {
        return Err(format!(
            "jpeg_finish_compress: {n} components, max {MAX_COMPS_IN_SCAN}"
        ));
    }
    if c.comp_info.is_null() {
        return Err("jpeg_finish_compress: dst cinfo has NULL comp_info; \
             call jpeg_copy_critical_parameters before jpeg_write_coefficients"
            .to_string());
    }
    if c.mem.is_null() {
        return Err("jpeg_finish_compress: dst cinfo->mem is NULL".to_string());
    }
    let mem: &memmgr::JpegMemoryMgr = unsafe { &*(c.mem as *const memmgr::JpegMemoryMgr) };
    let access_virt_barray: memmgr::AccessVirtBarrayFn = mem
        .access_virt_barray
        .ok_or("jpeg_finish_compress: access_virt_barray not wired")?;

    let comp_info_slice: &[JpegComponentInfoPublic] =
        unsafe { std::slice::from_raw_parts(c.comp_info, n) };

    // Pull quant tables. `JpegCoefficients::quant_tables` is in natural
    // (row-major) order (see the writer in
    // `src/api/coefficient.rs::write_coefficients`), and so is stock
    // libjpeg's `quantval` (`jpeglib.h` `JQUANT_TBL`), so a verbatim copy
    // is already in the right order.
    let mut quant_tables: Vec<[u16; 64]> = Vec::with_capacity(4);
    for slot in c.quant_tbl_ptrs.iter() {
        if slot.is_null() {
            quant_tables.push([0u16; 64]);
        } else {
            let q: &JQuantTblPublic = unsafe { &**slot };
            quant_tables.push(q.quantval);
        }
    }
    // Trim trailing all-zero tables (we want one-per-distinct-table-no
    // entries, not always 4). Find the highest used quant_tbl_no.
    let highest_used: usize = comp_info_slice
        .iter()
        .map(|ci| ci.quant_tbl_no.max(0) as usize)
        .max()
        .unwrap_or(0);
    quant_tables.truncate(highest_used + 1);

    // Cinfo pointer for `access_virt_barray` (it ignores the cinfo
    // arg in our memmgr but keep ABI shape).
    let cinfo_ptr: *mut c_void = c as *const JpegCompressPublic as *mut c_void;
    let array_slot: *const *mut memmgr::JVirtBarrayControl =
        handle as *const *mut memmgr::JVirtBarrayControl;

    // Recover blocks_x / blocks_y per component. The encoder
    // iterates MCU-aligned bounds, NOT the logical
    // `comp_info[ci].width_in_blocks` (which is intentionally
    // logical — see `publish_component_sizes`).
    // Compute MCU-aligned per-component block counts inline:
    //
    //   blocks_x = ceil(image_width  / (max_h * 8)) * h_samp
    //   blocks_y = ceil(image_height / (max_v * 8)) * v_samp
    //
    // This matches `transupp.c::jtransform_request_workspace`,
    // so for ops that allocated a fresh workspace barray the
    // computed value equals `barray.blocksperrow`. For no-workspace
    // ops where dst aliases the source's full barray
    // (`-flip horizontal`, `-crop +0+0`, etc.), the source
    // barray's extent overshoots the cropped/transformed dst
    // geometry — capping at the MCU-aligned dst count emits only
    // the cropped subset (caught by round-9 verification of
    // `-crop 16x16+0+0`).
    let max_h: u32 = (c.max_h_samp_factor.max(1)) as u32;
    let max_v: u32 = (c.max_v_samp_factor.max(1)) as u32;
    let img_w: u32 = if c.jpeg_width != 0 {
        c.jpeg_width
    } else {
        c.image_width
    };
    let img_h: u32 = if c.jpeg_height != 0 {
        c.jpeg_height
    } else {
        c.image_height
    };
    let imcu_w: u32 = img_w.div_ceil(max_h * 8);
    let imcu_h: u32 = img_h.div_ceil(max_v * 8);
    let mut components: Vec<libjpeg_turbo_rs::ComponentCoefficients> = Vec::with_capacity(n);
    for (ci, comp_info) in comp_info_slice.iter().enumerate() {
        // SAFETY: `array_slot[ci]` is a `JVirtBarrayControl*` placed
        // there by `jtransform_request_workspace` (or
        // `jpeg_read_coefficients` if no workspace was needed); both
        // paths use the cinfo's `request_virt_barray`, so the value
        // lives in our memory pool.
        let barray: *mut memmgr::JVirtBarrayControl = unsafe { *array_slot.add(ci) };
        if barray.is_null() {
            return Err(format!(
                "jpeg_finish_compress: foreign coef_arrays[{ci}] is NULL"
            ));
        }
        let (full_x, full_y): (u32, u32) =
            unsafe { ((*barray).blocksperrow, (*barray).rows_in_array) };
        let h_samp: u32 = (comp_info.h_samp_factor.max(1)) as u32;
        let v_samp: u32 = (comp_info.v_samp_factor.max(1)) as u32;

        // Logical extent — what transupp's `do_*` helpers actually
        // wrote into the workspace. For workspace transforms
        // (`-rotate`, `-transpose`, etc.) this is `comp_info[ci]
        // .{width,height}_in_blocks` as set by
        // `publish_component_sizes`. For the
        // no-workspace case where dst aliases the source's full
        // barray, the logical extent reflects the cropped/transformed
        // dst geometry, smaller than `full_x / full_y`. We must NOT
        // read past this — `jtransform_request_workspace` allocates
        // the workspace with `pre_zero=FALSE`, so positions beyond
        // the logical extent contain whatever `pool.push_block`
        // returned (uninit Rust allocator memory) — codex round-11
        // flagged this as UB.
        let log_x: u32 = if comp_info.width_in_blocks != 0 {
            comp_info.width_in_blocks.min(full_x)
        } else {
            full_x
        };
        let log_y: u32 = if comp_info.height_in_blocks != 0 {
            comp_info.height_in_blocks.min(full_y)
        } else {
            full_y
        };

        // MCU-padded extent — what stock libjpeg's encoder iterates.
        // For non-MCU-aligned image dimensions, this exceeds the
        // logical extent by up to one column/row of dummy blocks
        // per component. The encoder consumes
        // `JpegCoefficients::blocks` indexed as
        // `[by * blocks_x + bx]`, so we ship MCU-padded dims and
        // zero-pad the trailing region in the materialised Vec.
        let mcu_x_raw: u32 = imcu_w * h_samp;
        let mcu_y_raw: u32 = imcu_h * v_samp;
        let blocks_x: u32 = if mcu_x_raw != 0 {
            mcu_x_raw.max(log_x)
        } else {
            log_x
        };
        let blocks_y: u32 = if mcu_y_raw != 0 {
            mcu_y_raw.max(log_y)
        } else {
            log_y
        };

        let row_array: memmgr::JBlockArray = unsafe {
            access_virt_barray(cinfo_ptr, barray, 0, log_y, /*writable=*/ 0)
        };
        if row_array.is_null() {
            return Err(format!(
                "jpeg_finish_compress: access_virt_barray(comp={ci}) returned NULL"
            ));
        }

        // Initialise to zeros so the MCU-padded trailing column /
        // row is dummy (DC=0; the encoder's
        // `is_dummy → DC=prev_dc[ci]` branch then takes over).
        let total: usize = blocks_x as usize * blocks_y as usize;
        let mut blocks: Vec<[i16; 64]> = vec![[0i16; 64]; total];
        for r in 0..log_y as usize {
            // SAFETY: `access_virt_barray(start_row=0, num_rows=log_y)`
            // returned a contiguous run of `log_y` row pointers; each
            // row points at `full_x >= log_x` `JBlock`s (allocated by
            // `realize_virt_arrays_impl` through `barray_in_pool`). We only
            // read the first `log_x` columns to stay inside what transupp
            // initialised.
            let row_ptr: memmgr::JBlockRow = unsafe { *row_array.add(r) };
            let row_blocks: &[memmgr::JBlock] =
                unsafe { std::slice::from_raw_parts(row_ptr, log_x as usize) };
            // Foreign-array entries are populated in natural
            // row-major order (transupp's transformations index
            // coefficients as `block[i*8+j]`). Our encoder consumes
            // `JpegCoefficients.blocks` in zigzag order, so re-pack
            // each block here. Symmetric counterpart of the
            // `NATURAL_ORDER`-based zigzag→natural copy in
            // `jpeg_read_coefficients`.
            for (col, natural_block) in row_blocks.iter().enumerate() {
                let mut zigzag_block: [i16; 64] = [0; 64];
                for (natural_pos, &coef) in natural_block.iter().enumerate() {
                    let zigzag_pos: usize =
                        libjpeg_turbo_rs::common::quant_table::NATURAL_ORDER[natural_pos];
                    zigzag_block[zigzag_pos] = coef;
                }
                blocks[r * blocks_x as usize + col] = zigzag_block;
            }
        }
        components.push(libjpeg_turbo_rs::ComponentCoefficients {
            blocks,
            blocks_x: blocks_x as usize,
            blocks_y: blocks_y as usize,
            h_sampling: comp_info.h_samp_factor.max(1) as u8,
            v_sampling: comp_info.v_samp_factor.max(1) as u8,
            quant_table_index: comp_info.quant_tbl_no.max(0) as u8,
            component_id: comp_info.component_id.max(0) as u8,
        });
    }

    // Decide which dimension fields to use. `jpeg_width / jpeg_height`
    // (libjpeg 8+) reflect any IDCT scaling applied by the source
    // decompressor; transupp updates these to the output dims. For
    // pre-libjpeg-7 callers `image_width / image_height` is the
    // canonical home — fall back to it when jpeg_width/jpeg_height
    // is zero.
    let width: u32 = if c.jpeg_width != 0 {
        c.jpeg_width
    } else {
        c.image_width
    };
    let height: u32 = if c.jpeg_height != 0 {
        c.jpeg_height
    } else {
        c.image_height
    };

    // The core writers classify the output colorspace from
    // `saw_jfif_marker` / `adobe_transform` / component IDs exactly as
    // `jdapimin.c` classifies a source, then emit the JFIF or Adobe
    // header that `jpeg_set_colorspace` + `write_file_header` would —
    // the transform byte is derived from that classification (0 for
    // RGB/CMYK, 2 for YCCK), never copied from the source (P4-181).
    //
    // Arrays registered by *this* shim's `jpeg_read_coefficients`
    // carry the source's markers in the side-table CoefHandle, which
    // reproduces `jpeg_copy_critical_parameters` forwarding
    // `srcinfo->jpeg_color_space`. For 1-component outputs (transupp's
    // `-grayscale` no-workspace path leaves the dst cinfo at
    // `num_components = 1` while still handing us the registered
    // 3-component source array) the source's transform is dropped —
    // a stale APP14 on a grayscale stream is exactly what libjpeg's
    // parser would suppress on read (codex round-8 review of b7f690d).
    //
    // Foreign workspace arrays from transupp's `-rotate` etc. have no
    // side-table entry; there the destination cinfo is the only
    // source of truth. `write_JFIF_header` / `write_Adobe_marker` /
    // `jpeg_color_space` are folded into the classifier's two inputs,
    // which round-trips the four states `jpeg_set_colorspace` produces
    // (grayscale and YCbCr → JFIF; RGB and CMYK → Adobe 0; YCCK →
    // Adobe 2, the byte `emit_adobe_app14` derives at
    // `jcmarker.c:423-429`). It cannot express the states an application
    // reaches by hand — both flags clear (`JCS_UNKNOWN`, or
    // `write_JFIF_header = FALSE`), or `write_Adobe_marker` set on a
    // YCbCr destination — which `write_file_header` would honour; that
    // residue is tracked under P4-182. Any source APP14 transupp wanted
    // to keep has already been queued onto `pending_markers` via
    // `jcopy_markers_execute → jpeg_write_marker`.
    let (saw_jfif_marker, adobe_transform): (bool, Option<u8>) = match coef_lookup_handle(handle) {
        Some(handle_ptr) => {
            // SAFETY: the CoefHandle behind `handle_ptr` lives until
            // `jpeg_destroy_decompress` frees it, and this shared borrow
            // does not outlive the match arm.
            let inner: &libjpeg_turbo_rs::JpegCoefficients = unsafe { &(*handle_ptr).inner };
            let adobe_transform: Option<u8> = if n == 3 || n == 4 {
                inner.adobe_transform
            } else {
                None
            };
            (inner.saw_jfif_marker, adobe_transform)
        }
        None => {
            let adobe_transform: Option<u8> = if c.write_Adobe_marker != 0 {
                Some(match c.jpeg_color_space {
                    JCS_YCBCR => 1,
                    JCS_YCCK => 2,
                    _ => 0,
                })
            } else {
                None
            };
            (c.write_JFIF_header != 0, adobe_transform)
        }
    };

    Ok(libjpeg_turbo_rs::JpegCoefficients {
        width: width.min(u16::MAX as u32) as u16,
        height: height.min(u16::MAX as u32) as u16,
        data_precision: c.data_precision.clamp(0, 16) as u8,
        components,
        quant_tables,
        restart_interval: c.restart_interval.min(65535) as u16,
        density_unit: c.density_unit,
        x_density: c.X_density,
        y_density: c.Y_density,
        saw_jfif_marker,
        adobe_transform,
    })
}

/// Encode the previously-stashed coefficient handle and stream the bytes
/// through the destination manager. Called from `jpeg_finish_compress`
/// when `global_state == CSTATE_WRCOEFS`. Markers and the ICC profile
/// recorded between `jpeg_write_coefficients` and now are injected after
/// SOI, so calls like `jpeg_write_marker(...)` interleave correctly.
fn run_coefficient_writer_and_flush(
    c: &mut JpegCompressPublic,
    priv_state: &mut CompressPrivate,
) -> Result<(), ClassicRaise> {
    let handle: *const c_void = priv_state.pending_coef_arrays;
    if handle.is_null() {
        priv_state.last_error =
            CString::new("jpeg_finish_compress: no stashed coefficient handle").unwrap_or_default();
        return Err(ENCODE_FAILED);
    }
    // Two valid handle shapes are accepted:
    //
    // 1. **In-process round trip** — the caller passed back the exact
    //    pointer returned from this shim's `jpeg_read_coefficients`.
    //    The pointer is registered in `coef_array_to_handle_table`
    //    against the parsed `CoefHandle`. We pull the cached
    //    `JpegCoefficients` and skip the per-barray re-read.
    //
    // 2. **Foreign virtual coefficient array** (the stock `transupp` /
    //    `jtransform_adjust_parameters` path used by `jpegtran`) — the
    //    pointer is a `jvirt_barray_ptr *` allocated through some
    //    cinfo's `mem` manager, with one entry per component.
    //    Materialise a fresh `JpegCoefficients` by walking the dst
    //    cinfo's `comp_info[]` and reading each barray via
    //    `cinfo->mem->access_virt_barray`. Quant tables, dimensions,
    //    restart, density, and Adobe metadata come from the dst cinfo
    //    state set up by `jpeg_copy_critical_parameters`,
    //    `jtransform_adjust_parameters`, and `jcopy_markers_execute`.
    // Decide which path materialises the JpegCoefficients:
    //
    // * If dst cinfo already has its compress-side metadata wired up
    //   (`num_components > 0` and non-NULL `comp_info`), prefer the
    //   foreign-array materialise path — even when the handle
    //   pointer happens to be in our side table. transupp's
    //   no-workspace transforms (`-flip h`, `-grayscale`) hand
    //   `jpeg_write_coefficients` the **same** pointer that came
    //   out of `jpeg_read_coefficients` and then mutate those
    //   arrays in place during `jtransform_execute_transformation`.
    //   Cloning the cached `CoefHandle` would emit the original
    //   (unmodified) source — caught by codex review of 809f52a.
    //
    // * Otherwise (the in-process round trip without a metadata
    //   copy, e.g. `write_coefficients_roundtrip_pixel_exact`), the
    //   side-table shortcut returns the cached `JpegCoefficients`
    //   and skips the per-barray re-read.
    let dst_has_metadata: bool = c.num_components > 0 && !c.comp_info.is_null() && !c.mem.is_null();
    let mut adjusted: libjpeg_turbo_rs::JpegCoefficients = if dst_has_metadata {
        match materialize_foreign_coef_arrays(c, handle) {
            Ok(coeffs) => coeffs,
            Err(msg) => {
                priv_state.last_error = CString::new(msg).unwrap_or_default();
                return Err(ENCODE_FAILED);
            }
        }
    } else {
        match coef_lookup_handle(handle) {
            Some(handle_ptr) => {
                // SAFETY: lookup table only stores pointers that
                // were just boxed inside a live `DecompressPrivate`
                // and whose owning cinfo has not yet had
                // `jpeg_destroy_decompress` /
                // `jpeg_finish_decompress` /
                // `jpeg_abort_decompress` run on it (those
                // tear-downs all call `coef_unregister_array`).
                unsafe { (*handle_ptr).inner.clone() }
            }
            None => match materialize_foreign_coef_arrays(c, handle) {
                Ok(coeffs) => coeffs,
                Err(msg) => {
                    priv_state.last_error = CString::new(msg).unwrap_or_default();
                    return Err(ENCODE_FAILED);
                }
            },
        }
    };
    if c.restart_interval != 0 {
        adjusted.restart_interval = c.restart_interval as u16;
    } else if c.restart_in_rows > 0 && c.progressive_mode == 0 {
        // Fold row-mode (`-restart Nrows`) into byte-mode the way
        // `jcomaster.c::initial_setup` does for non-progressive output.
        let max_h: u8 = adjusted
            .components
            .iter()
            .map(|cc| cc.h_sampling)
            .max()
            .unwrap_or(1);
        let stride: u32 = (max_h as u32).saturating_mul(8).max(1);
        let mcus_per_row: u32 = (adjusted.width as u32).div_ceil(stride);
        let interval: u32 = (c.restart_in_rows as u32).saturating_mul(mcus_per_row);
        adjusted.restart_interval = interval.min(65535) as u16;
    }
    // Match the requested output coding mode — the same compress
    // parameters that drive `run_encoder_and_flush` for the pixel-encode
    // path also gate the coefficient-encode path, so jpegtran flags like
    // `-progressive`, `-arithmetic`, and `-optimize` produce the right
    // SOF / entropy variant. Pass `restart_in_rows` through to the
    // progressive writers (Huffman + arithmetic both honor it) so
    // `-restart Nb` produces row-mode markers.
    let restart_rows: Option<u16> = if c.restart_in_rows > 0 {
        Some(c.restart_in_rows as u16)
    } else {
        None
    };
    // 12-bit transcode (e.g. `monkey12.jpg`) MUST go through the
    // optimised Huffman writer: the non-optimised path uses standard
    // Annex K tables that only define DC categories 0..=11, so any
    // 12-bit DC diff that lands in category 12..=15 would silently
    // encode as a zero-bit code. Forcing the optimised path here means
    // a caller that copies critical parameters from a 12-bit source
    // (which sets `data_precision = 12` after `jpeg_set_defaults`
    // already left `optimize_coding = 0`) still produces a valid
    // stream. Mirrors the auto-promote in `jpeg_set_defaults` at the
    // top of this file.
    let force_optimize: bool = c.data_precision > 8;
    // Encode + push live in this scope so all heap-owning locals
    // (`adjusted`, `encoded`, `with_markers`) are dropped before the flush
    // is judged; `jpeg_finish_compress` raises any failure after this helper
    // returns, and that may `longjmp` past Rust destructors.
    let push_status: Option<bool> = (|| -> Option<bool> {
        let bytes_result: libjpeg_turbo_rs::Result<Vec<u8>> =
            if c.progressive_mode != 0 && c.arith_code != 0 {
                libjpeg_turbo_rs::write_coefficients_progressive_arithmetic(&adjusted, restart_rows)
            } else if c.progressive_mode != 0 {
                libjpeg_turbo_rs::write_coefficients_progressive(&adjusted, restart_rows)
            } else if c.arith_code != 0 {
                libjpeg_turbo_rs::write_coefficients_arithmetic(&adjusted)
            } else if c.optimize_coding != 0 || force_optimize {
                libjpeg_turbo_rs::write_coefficients_optimized(&adjusted)
            } else {
                libjpeg_turbo_rs::write_coefficients(&adjusted)
            };
        let raw_encoded: Vec<u8> = match bytes_result {
            Ok(b) => b,
            Err(e) => {
                priv_state.last_error =
                    CString::new(format!("jpeg_finish_compress: {e}")).unwrap_or_default();
                return None;
            }
        };
        // The core writer already emitted the JFIF/Adobe header that
        // `write_file_header` would (see `materialize_foreign_coef_arrays`
        // for how the classification inputs are chosen), so the stream
        // only needs the caller's queued markers spliced in after it.
        let with_markers: Vec<u8> =
            if priv_state.pending_markers.is_empty() && priv_state.icc_profile.is_none() {
                raw_encoded
            } else {
                let r = inject_markers_after_soi(&raw_encoded, priv_state);
                drop(raw_encoded);
                r
            };
        let ok = push_bytes_through_dest_mgr(c, priv_state, &with_markers);
        drop(with_markers);
        Some(ok)
    })();
    drop(adjusted);
    priv_state.pending_coef_arrays = std::ptr::null();

    match push_status {
        None => Err(ENCODE_FAILED),
        Some(completed) => finish_dest_flush(priv_state, completed),
    }
}

/// Publish two integer parameters and emit a message through `cinfo->err` —
/// upstream's `WARNMS2` (`level = -1`) and `TRACEMS2` (`level = 4`) macros
/// (`jerror.h`). Both always set `msg_code`/`msg_parm` and always call
/// `emit_message`; the manager decides whether anything is printed.
///
/// `msg_parm` is a union whose integer branch is `int i[8]`; writing the two
/// parameters as native-endian `c_int` at offsets 0 and 4 is what a C caller's
/// `format_message` reads back.
///
/// Holds no reference across the callback: `emit_message` receives `cinfo`, and
/// a conforming manager may read or write that same object, so keeping a live
/// `&mut` over the call would alias it.
///
/// # Safety
/// `cinfo` must be NULL or point to a struct whose first pointer-sized field is
/// the `err` slot (`j_common_ptr` layout).
unsafe fn emit_message2(cinfo: *mut c_void, msg_code: c_int, p0: c_int, p1: c_int, level: c_int) {
    if cinfo.is_null() {
        return;
    }
    // SAFETY: caller guarantees `j_common_ptr` layout.
    let err_ptr: *mut JpegErrorMgr = unsafe { (cinfo as *const *mut JpegErrorMgr).read() };
    if err_ptr.is_null() {
        return;
    }
    // Scoped so the borrow ends before `emit` is called.
    let emit: Option<unsafe extern "C" fn(*mut c_void, c_int)> = {
        // SAFETY: `err_ptr` is non-NULL and ABI-shaped.
        let err: &mut JpegErrorMgr = unsafe { &mut *err_ptr };
        err.msg_code = msg_code;
        err.msg_parm[0..4].copy_from_slice(&p0.to_ne_bytes());
        err.msg_parm[4..8].copy_from_slice(&p1.to_ne_bytes());
        err.emit_message
    };
    if let Some(emit) = emit {
        // SAFETY: caller-provided callback with the libjpeg prototype; no Rust
        // reference into `cinfo` or `err` is live here.
        unsafe { emit(cinfo, level) };
    }
}

/// `WARNMS` / `TRACEMS` — a message with no integer parameters.
///
/// Upstream's single-argument macros set `msg_code` and call `emit_message`
/// without touching `msg_parm`, so this leaves those bytes alone too rather
/// than zeroing them.
///
/// # Safety
/// As [`emit_message2`].
unsafe fn emit_message_no_parms(cinfo: *mut c_void, msg_code: c_int, level: c_int) {
    if cinfo.is_null() {
        return;
    }
    // SAFETY: caller guarantees `j_common_ptr` layout.
    let err_ptr: *mut JpegErrorMgr = unsafe { (cinfo as *const *mut JpegErrorMgr).read() };
    if err_ptr.is_null() {
        return;
    }
    let emit: Option<unsafe extern "C" fn(*mut c_void, c_int)> = {
        // SAFETY: non-NULL and ABI-shaped; the borrow ends with this block.
        let err: &mut JpegErrorMgr = unsafe { &mut *err_ptr };
        err.msg_code = msg_code;
        err.emit_message
    };
    if let Some(emit) = emit {
        // SAFETY: caller-provided callback; no Rust reference is live here.
        unsafe { emit(cinfo, level) };
    }
}

/// Local copy of the source cursor — upstream's `INPUT_VARS`.
///
/// libjpeg's contract (`jdmarker.c:118-121`): *"cinfo->src->next_input_byte and
/// ->bytes_in_buffer reflect the current restart point; we update them only
/// when we have reached a suitable place to restart if a suspension occurs."*
///
/// That is load-bearing, not stylistic. Committing every byte eagerly would
/// consume a speculative prefix that a suspension is supposed to leave
/// re-readable — e.g. a chunk ending on `0xFF`, or between `0xFF` and a stuffed
/// `0x00`. On retry the source would resume past the marker code and treat it
/// as discarded data.
///
/// Only raw pointers are held, so nothing aliases `cinfo` or the manager across
/// `fill_input_buffer` — which is specifically required to mutate the manager.
struct ResyncInput {
    src: *mut JpegSourceMgr,
    next: *const u8,
    remaining: usize,
}

impl ResyncInput {
    /// `INPUT_VARS`.
    ///
    /// # Safety
    /// `src` must be non-NULL and follow the `jpeg_source_mgr` ABI.
    unsafe fn load(src: *mut JpegSourceMgr) -> Self {
        // SAFETY: caller asserts `src` is live and ABI-shaped; the borrow ends
        // with this statement.
        let (next, remaining) = unsafe { ((*src).next_input_byte, (*src).bytes_in_buffer) };
        Self {
            src,
            next,
            remaining,
        }
    }

    /// `INPUT_SYNC` — commit the local cursor. Call only at a restart boundary.
    ///
    /// # Safety
    /// As [`ResyncInput::load`].
    unsafe fn sync(&self) {
        // SAFETY: as above; the borrow ends with this statement.
        unsafe {
            (*self.src).next_input_byte = self.next;
            (*self.src).bytes_in_buffer = self.remaining;
        }
    }

    /// `INPUT_BYTE`. `None` means suspension, which callers turn into `FALSE`.
    ///
    /// Deliberately does **not** sync before `fill_input_buffer`, matching
    /// upstream's note on `MAKE_BYTE_AVAIL`.
    ///
    /// # Safety
    /// As [`ResyncInput::load`], and `cinfo` must be the object owning `src`.
    unsafe fn byte(&mut self, cinfo: *mut c_void) -> Option<c_int> {
        if self.remaining == 0 {
            // Read the callback out first so no reference is live across it.
            // SAFETY: `src` is live and ABI-shaped.
            let fill = unsafe { (*self.src).fill_input_buffer }?;
            // SAFETY: caller-provided callback with the libjpeg prototype.
            if unsafe { fill(cinfo) } == 0 {
                return None; // FALSE = suspend
            }
            // `INPUT_RELOAD`.
            // SAFETY: as above.
            let (next, remaining) =
                unsafe { ((*self.src).next_input_byte, (*self.src).bytes_in_buffer) };
            self.next = next;
            self.remaining = remaining;
            if self.remaining == 0 || self.next.is_null() {
                // A manager that returns TRUE without supplying bytes would
                // spin forever; treat it as suspension instead of looping.
                return None;
            }
        }
        if self.next.is_null() {
            return None;
        }
        // SAFETY: `remaining > 0` and `next` is non-NULL, so this read is
        // inside the window the manager's ABI promises.
        let byte: u8 = unsafe { *self.next };
        // SAFETY: advancing by one within that same window.
        self.next = unsafe { self.next.add(1) };
        self.remaining -= 1;
        Some(byte as c_int)
    }
}

/// Scan forward to the next marker — upstream's `next_marker` (`jdmarker.c`).
///
/// Sets `cinfo->unread_marker` and returns `true`; returns `false` for
/// suspension. Skips non-`FF` bytes, swallows `FF` padding runs, and discards
/// stuffed-zero (`FF 00`) sequences, counting discarded bytes so the
/// `JWRN_EXTRANEOUS_DATA` warning reports the same figure C does.
///
/// Sync points match upstream exactly: after each discarded non-`FF` byte (so a
/// suspending manager can drop it from its buffer), after each discarded
/// `FF 00` pair, and once on success. A suspension anywhere else leaves the
/// manager's cursor at the last committed restart point, so the retry re-reads
/// the speculative prefix rather than losing it.
///
/// `discarded` is the caller's working copy of the persistent count upstream
/// keeps in `cinfo->marker->discarded_bytes`: [`resync_to_restart_impl`] loads
/// it from `DecompressPrivate::resync_discarded_bytes` on entry and writes it
/// back at every exit, so a scan split by suspension reports the whole span —
/// pinned by `capi_resync_suspend`'s s4 against stock.
///
/// # Safety
/// `cinfo` must be a live decompress object whose `src` is non-NULL and follows
/// the `jpeg_source_mgr` ABI.
unsafe fn resync_next_marker(
    cinfo: *mut c_void,
    src: *mut JpegSourceMgr,
    discarded: &mut c_int,
) -> bool {
    // SAFETY: caller asserts `src` is live and ABI-shaped.
    let mut input: ResyncInput = unsafe { ResyncInput::load(src) };
    loop {
        // SAFETY: forwarded to `ResyncInput::byte`'s contract.
        let mut byte: c_int = match unsafe { input.byte(cinfo) } {
            Some(b) => b,
            None => return false,
        };
        // Skip non-FF bytes. Upstream syncs after each one so a suspending
        // source can discard it; we do the same.
        while byte != 0xFF {
            *discarded = discarded.saturating_add(1);
            // SAFETY: as above.
            unsafe { input.sync() };
            // SAFETY: as above.
            byte = match unsafe { input.byte(cinfo) } {
                Some(b) => b,
                None => return false,
            };
        }
        // Swallow duplicate FF padding. Extra FFs are legal pad bytes and are
        // not counted as discarded; no sync here, so a suspension mid-run
        // re-reads from the last committed point.
        loop {
            // SAFETY: as above.
            byte = match unsafe { input.byte(cinfo) } {
                Some(b) => b,
                None => return false,
            };
            if byte != 0xFF {
                break;
            }
        }
        if byte != 0 {
            // A real marker.
            if *discarded != 0 {
                // SAFETY: `cinfo` has `j_common_ptr` layout.
                unsafe { emit_message2(cinfo, JWRN_EXTRANEOUS_DATA, *discarded, byte, -1) };
                *discarded = 0;
            }
            // SAFETY: `cinfo` is a live decompress object; the borrow ends here
            // and no callback runs while it is held.
            unsafe { (*(cinfo as *mut JpegDecompressPublic)).unread_marker = byte };
            // SAFETY: success is a restart boundary — commit the cursor.
            unsafe { input.sync() };
            return true;
        }
        // FF 00 is a stuffed zero inside entropy data: discard it and retry.
        *discarded = discarded.saturating_add(2);
        // SAFETY: upstream syncs here too.
        unsafe { input.sync() };
    }
}

/// Write the resync scan's working extraneous-byte count back to the private
/// state — the shim's stand-in for upstream's `cinfo->marker->discarded_bytes`
/// (P4-97). A no-op for a cinfo this shim did not create. Uses a scoped
/// borrow; never called while a caller callback is running.
fn store_resync_discarded(cinfo: *mut c_void, count: c_int) {
    let _: Option<()> = with_decompress_private(cinfo, |p| p.resync_discarded_bytes = count);
}

/// The C default `resync_to_restart` algorithm (`jdmarker.c`), shared by the
/// exported [`jpeg_resync_to_restart`] and by the source manager's installed
/// default callback so the two cannot drift (P4-97).
///
/// Upstream's decision table, reproduced exactly:
///
/// * marker `< M_SOF0` — bogus data, scan forward (action 2)
/// * valid non-restart marker — leave unread so the entropy decoder processes
///   an empty segment (action 3)
/// * `RST(desired+1)` / `RST(desired+2)` — one of the next two expected
///   restarts, also action 3
/// * `RST(desired-1)` / `RST(desired-2)` — a prior restart, scan forward
/// * anything else (the desired restart, or one more than two away) — discard
///   the marker and resume (action 1)
///
/// Returns `FALSE` only for suspension.
///
/// # Safety
/// `cinfo` must be NULL or a live `JpegDecompressPublic` whose source manager
/// follows the libjpeg ABI.
unsafe fn resync_to_restart_impl(cinfo: *mut c_void, desired: c_int) -> CBoolean {
    // Only raw pointers are held across callbacks: `emit_message` and
    // `fill_input_buffer` both receive `cinfo` and may legitimately touch it, so
    // a live `&mut JpegDecompressPublic` spanning either would alias it. Each
    // field access below takes a fresh short-lived reference instead.
    if unsafe { cinfo_mut(cinfo) }.is_none() {
        // Upstream would have dereferenced; there is nothing meaningful to do
        // with a NULL cinfo, and claiming success would be the old lie.
        return 0;
    }
    let cinfo_typed: *mut JpegDecompressPublic = cinfo as *mut JpegDecompressPublic;

    // SAFETY: non-NULL and ABI-shaped; the borrow ends with this statement.
    let mut marker: c_int = unsafe { (*cinfo_typed).unread_marker };
    // Upstream keeps the extraneous-byte count in the private marker state
    // (`cinfo->marker->discarded_bytes`, `jpegint.h:395`), so a scan split
    // by suspension still reports the whole span when the eventual
    // `JWRN_EXTRANEOUS_DATA` fires. The local is the working copy; every
    // exit below writes it back. A cinfo this shim did not create has no
    // private state — the count is then call-local, which can only shrink
    // the figure in the warning, never change the action or return value.
    let mut discarded: c_int =
        with_decompress_private(cinfo, |p| p.resync_discarded_bytes).unwrap_or(0);

    // `cinfo->src` is deliberately *not* cached here. Upstream calls
    // `next_marker(cinfo)` after the warning and trace, and that re-reads
    // `cinfo->src` through `INPUT_VARS` each time (`jdmarker.c:1222-1249`). A
    // custom `emit_message` is allowed to swap the source manager while
    // handling `JWRN_MUST_RESYNC` or `JTRC_RECOVERY_ACTION`; a pre-callback
    // snapshot would keep scanning the old one, and become a use-after-free if
    // the caller released it.

    // Always put up a warning, exactly as upstream does before deciding.
    // SAFETY: `cinfo` is non-NULL here and has `j_common_ptr` layout.
    unsafe { emit_message2(cinfo, JWRN_MUST_RESYNC, marker, desired, -1) };

    loop {
        // Upstream writes the two action-3 cases as separate arms; they are
        // merged here because clippy rejects identical blocks. The conditions
        // stay disjoint — a non-restart marker is outside `M_RST0..=M_RST7`,
        // while `RST(desired+1)`/`RST(desired+2)` are inside it — so the
        // decision table is unchanged.
        let action: u8 = if marker < M_SOF0 {
            2 // invalid marker: certainly bogus data
        } else if !(M_RST0..=M_RST7).contains(&marker)
            || marker == M_RST0 + ((desired + 1) & 7)
            || marker == M_RST0 + ((desired + 2) & 7)
        {
            // Either a valid non-restart marker (action 3 keeps us from
            // overrunning the end of a scan), or one of the next two expected
            // restarts (we missed `desired`, probably corrupted).
            3
        } else if marker == M_RST0 + ((desired - 1) & 7) || marker == M_RST0 + ((desired - 2) & 7) {
            2 // a prior restart, so advance
        } else {
            1 // desired restart, or too far away to trust
        };

        // Upstream traces the chosen action on every iteration, *before*
        // applying it (`jdmarker.c:1241`). `TRACEMS2` sets `err->msg_code` and
        // the two parameters unconditionally — the manager decides whether to
        // print — so skipping it would leave `msg_code` at `JWRN_MUST_RESYNC`
        // where a C consumer expects `JTRC_RECOVERY_ACTION`.
        // SAFETY: `cinfo` is non-NULL and has `j_common_ptr` layout.
        unsafe { emit_message2(cinfo, JTRC_RECOVERY_ACTION, marker, c_int::from(action), 4) };

        match action {
            1 => {
                // Discard the marker and let the entropy decoder resume.
                // SAFETY: live and ABI-shaped; borrow ends with the statement.
                unsafe { (*cinfo_typed).unread_marker = 0 };
                store_resync_discarded(cinfo, discarded);
                return 1;
            }
            2 => {
                // Re-read the source manager *after* the callbacks above, as
                // upstream's `next_marker(cinfo)` does.
                // SAFETY: non-NULL and ABI-shaped; borrow ends with this stmt.
                let src: *mut JpegSourceMgr = unsafe { (*cinfo_typed).src };
                if src.is_null() {
                    // Nothing to scan forward through. Upstream would have
                    // dereferenced `datasrc`; reporting suspension is the
                    // honest answer, and never claiming success is the point of
                    // this item.
                    store_resync_discarded(cinfo, discarded);
                    return 0;
                }
                // SAFETY: `cinfo` is live and `src` is its ABI-shaped manager.
                if !unsafe { resync_next_marker(cinfo, src, &mut discarded) } {
                    // Suspension mid-scan: the count survives in the private
                    // state so the retry resumes it, as upstream's marker
                    // struct does.
                    store_resync_discarded(cinfo, discarded);
                    return 0;
                }
                store_resync_discarded(cinfo, discarded);
                // SAFETY: as above.
                marker = unsafe { (*cinfo_typed).unread_marker };
            }
            _ => {
                // Return without advancing: the entropy decoder is forced to
                // process an empty segment and will re-see this marker.
                store_resync_discarded(cinfo, discarded);
                return 1;
            }
        }
    }
}

/// `jpeg_resync_to_restart(cinfo, desired) -> boolean`.
///
/// The default `resync_to_restart` method a data source manager uses when it
/// has no better recovery strategy. `read_restart_marker` calls it when it
/// finds a marker other than the restart marker it expected;
/// `cinfo->unread_marker` is the marker actually found and `desired` is the
/// restart number (0..7) that was wanted.
///
/// Returns `FALSE` only if suspension is required.
///
/// This is upstream's algorithm from `jdmarker.c`, not a constant `TRUE`. It
/// previously returned `TRUE` unconditionally while claiming to "match the
/// function libjpeg installs as the default" — a consumer relying on it to
/// recover a corrupt stream got a silent lie instead of recovery (P4-97).
///
/// # Safety
///
/// `cinfo` must be NULL, or a live `j_decompress_ptr` whose `src` follows the
/// libjpeg `jpeg_source_mgr` ABI. This reads and writes `cinfo->unread_marker`,
/// pulls bytes through `src->fill_input_buffer`, and emits warnings through
/// `cinfo->err`, so all three must be valid for the duration of the call.
#[no_mangle]
pub unsafe extern "C" fn jpeg_resync_to_restart(cinfo: *mut c_void, desired: c_int) -> CBoolean {
    crate::unwind_guard!(raise cinfo, 0, {
        // SAFETY: the caller's obligation, restated above.
        unsafe { resync_to_restart_impl(cinfo, desired) }
    })
}

/// `jcopy_block_row(input_row, output_row, num_blocks)`.
///
/// Internal libjpeg-turbo helper used by `transupp.c`. Copies
/// `num_blocks` DCT blocks (each 64 `JCOEF` = `i16` values) from input
/// to output. Despite being "internal", libjpeg-turbo exports it from
/// the shared library so consumers that compile against `jpegint.h`
/// link cleanly against our shim.
///
/// # Safety
///
/// C ABI entry point. `input_row`, `output_row` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jcopy_block_row(
    input_row: *const i16,
    output_row: *mut i16,
    num_blocks: JDimension,
) {
    crate::unwind_guard!((), {
        if input_row.is_null() || output_row.is_null() || num_blocks == 0 {
            return;
        }
        // Checked, because this is a `copy_nonoverlapping` *length*: a
        // saturated `usize::MAX` here would copy the address space rather than
        // report the overflow. `num_blocks` is caller-supplied
        // (P4-139 criterion 3).
        let samples: usize = match (num_blocks as usize).checked_mul(64) {
            Some(s) => s,
            None => return,
        };
        // SAFETY: caller-supplied buffers of exactly `samples` i16 entries.
        unsafe {
            std::ptr::copy_nonoverlapping(input_row, output_row, samples);
        }
    })
}

/// `jdiv_round_up(a, b) -> long`.
///
/// Internal libjpeg utility: ceiling-divide for non-negative integers.
/// Matches `jutils.c::jdiv_round_up`.
#[no_mangle]
pub extern "C" fn jdiv_round_up(a: c_long, b: c_long) -> c_long {
    crate::unwind_guard!(0, {
        if b == 0 {
            return 0;
        }
        (a + b - 1) / b
    })
}

// ---------------------------------------------------------------------------
// Test-only accessors (encode side). Mirror the decode-side pattern so
// tests don't have to lock in field offsets.
// ---------------------------------------------------------------------------
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_set_compress_dims(
    cinfo: *mut c_void,
    width: u32,
    height: u32,
    input_components: c_int,
    in_color_space: c_int,
) {
    crate::unwind_guard!((), {
        if let Some(c) = unsafe { cinfo_compress_mut(cinfo) } {
            c.image_width = width;
            c.image_height = height;
            c.input_components = input_components;
            c.in_color_space = in_color_space;
        }
    })
}

/// Test helper: flip the `progressive_mode` field of a compress cinfo
/// without going through the full `jpeg_simple_progression` path. Used to
/// verify the `jpeg_write_coefficients` → `jpeg_finish_compress` flow
/// honors progressive output between the two calls.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_set_progressive(cinfo: *mut c_void, progressive: c_int) {
    crate::unwind_guard!((), {
        if let Some(c) = unsafe { cinfo_compress_mut(cinfo) } {
            c.progressive_mode = progressive;
        }
    })
}

/// Test helper: set `restart_in_rows` directly. Mirrors `jpegtran
/// -restart Nrows` so the coefficient writer's row-mode → byte-mode
/// conversion can be exercised without a full simple_progression call.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_set_restart_in_rows(cinfo: *mut c_void, rows: c_int) {
    crate::unwind_guard!((), {
        if let Some(c) = unsafe { cinfo_compress_mut(cinfo) } {
            c.restart_in_rows = rows;
        }
    })
}

/// Test helper: set the public `restart_interval` field directly, matching
/// consumers such as OpenCV that configure block-mode restarts through the
/// ordinary v8 cinfo layout.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_set_restart_interval(cinfo: *mut c_void, interval: c_uint) {
    crate::unwind_guard!((), {
        if let Some(c) = unsafe { cinfo_compress_mut(cinfo) } {
            c.restart_interval = interval;
        }
    })
}

/// Test helper: toggle `arith_code` directly. Mirrors `jpegtran
/// -arithmetic` so the coefficient transcode path's arithmetic dispatch
/// can be exercised in tests.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_set_arith_code(cinfo: *mut c_void, arith: c_int) {
    crate::unwind_guard!((), {
        if let Some(c) = unsafe { cinfo_compress_mut(cinfo) } {
            c.arith_code = arith as CBoolean;
        }
    })
}

/// Test helper: set the public optimized-Huffman flag without relying on a
/// private Rust struct layout in dlopen-based integration tests.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_set_optimize_coding(cinfo: *mut c_void, optimize: c_int) {
    crate::unwind_guard!((), {
        if let Some(c) = unsafe { cinfo_compress_mut(cinfo) } {
            c.optimize_coding = optimize as CBoolean;
        }
    })
}

/// Test helper: set the public input-smoothing field at the classic C-ABI
/// boundary exercised by the scanline encoder matrix.
///
/// # Safety
///
/// C ABI entry point. `cinfo` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_set_smoothing_factor(cinfo: *mut c_void, smoothing: c_int) {
    crate::unwind_guard!((), {
        if let Some(c) = unsafe { cinfo_compress_mut(cinfo) } {
            c.smoothing_factor = smoothing;
        }
    })
}
/// # Safety
///
/// C ABI entry point. `cinfo`, `out_num_components`, `out_jpeg_color_space`, `out_in_color_space` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn jpeg_capi_test_get_compress_state(
    cinfo: *mut c_void,
    out_num_components: *mut c_int,
    out_jpeg_color_space: *mut c_int,
    out_in_color_space: *mut c_int,
) {
    crate::unwind_guard!((), {
        if let Some(c) = unsafe { cinfo_compress_mut(cinfo) } {
            unsafe {
                if !out_num_components.is_null() {
                    *out_num_components = c.num_components;
                }
                if !out_jpeg_color_space.is_null() {
                    *out_jpeg_color_space = c.jpeg_color_space;
                }
                if !out_in_color_space.is_null() {
                    *out_in_color_space = c.in_color_space;
                }
            }
        }
    })
}

// Compile-time layout assertions (encode).
//
// Every offset below is computed from `references/libjpeg-turbo/src/jpeglib.h`
// for `JPEG_LIB_VERSION >= 80` on LP64. If Rust's default struct packing
// ever diverges from the C layout, these fail at build time before a
// broken ABI reaches the linker.
//
// Gated exactly like the decompress block above: the constants are LP64
// numerology, so on ILP32 or LLP64 they would fail the *build* rather
// than flag a real mismatch. This block was the one ungated straggler
// that made the whole crate uncompilable on 32-bit targets (P4-139
// criterion 5's 32-bit-leg finding, #478).
#[cfg(all(target_pointer_width = "64", not(windows)))]
const _: () = {
    // --- jpeg_common_fields -------------------------------------------
    assert!(std::mem::offset_of!(JpegCompressPublic, err) == 0);
    assert!(std::mem::offset_of!(JpegCompressPublic, mem) == 8);
    assert!(std::mem::offset_of!(JpegCompressPublic, progress) == 16);
    assert!(std::mem::offset_of!(JpegCompressPublic, client_data) == 24);
    assert!(std::mem::offset_of!(JpegCompressPublic, is_decompressor) == 32);
    assert!(std::mem::offset_of!(JpegCompressPublic, global_state) == 36);
    // --- destination mgr + image description ---------------------------
    assert!(std::mem::offset_of!(JpegCompressPublic, dest) == 40);
    assert!(std::mem::offset_of!(JpegCompressPublic, image_width) == 48);
    assert!(std::mem::offset_of!(JpegCompressPublic, image_height) == 52);
    assert!(std::mem::offset_of!(JpegCompressPublic, input_components) == 56);
    assert!(std::mem::offset_of!(JpegCompressPublic, in_color_space) == 60);
    // `double input_gamma` is 8-byte aligned — offset must land on 64.
    assert!(std::mem::offset_of!(JpegCompressPublic, input_gamma) == 64);
    // --- JPEG_LIB_VERSION >= 70 scale fields --------------------------
    assert!(std::mem::offset_of!(JpegCompressPublic, scale_num) == 72);
    assert!(std::mem::offset_of!(JpegCompressPublic, scale_denom) == 76);
    assert!(std::mem::offset_of!(JpegCompressPublic, jpeg_width) == 80);
    assert!(std::mem::offset_of!(JpegCompressPublic, jpeg_height) == 84);
    // --- primary compression parameters -------------------------------
    assert!(std::mem::offset_of!(JpegCompressPublic, data_precision) == 88);
    assert!(std::mem::offset_of!(JpegCompressPublic, num_components) == 92);
    assert!(std::mem::offset_of!(JpegCompressPublic, jpeg_color_space) == 96);
    assert!(std::mem::offset_of!(JpegCompressPublic, comp_info) == 104);
    assert!(std::mem::offset_of!(JpegCompressPublic, quant_tbl_ptrs) == 112);
    assert!(std::mem::offset_of!(JpegCompressPublic, q_scale_factor) == 144);
    assert!(std::mem::offset_of!(JpegCompressPublic, dc_huff_tbl_ptrs) == 160);
    assert!(std::mem::offset_of!(JpegCompressPublic, ac_huff_tbl_ptrs) == 192);
    assert!(std::mem::offset_of!(JpegCompressPublic, arith_dc_L) == 224);
    assert!(std::mem::offset_of!(JpegCompressPublic, arith_dc_U) == 240);
    assert!(std::mem::offset_of!(JpegCompressPublic, arith_ac_K) == 256);
    assert!(std::mem::offset_of!(JpegCompressPublic, num_scans) == 272);
    assert!(std::mem::offset_of!(JpegCompressPublic, scan_info) == 280);
    assert!(std::mem::offset_of!(JpegCompressPublic, raw_data_in) == 288);
    assert!(std::mem::offset_of!(JpegCompressPublic, arith_code) == 292);
    assert!(std::mem::offset_of!(JpegCompressPublic, optimize_coding) == 296);
    assert!(std::mem::offset_of!(JpegCompressPublic, CCIR601_sampling) == 300);
    assert!(std::mem::offset_of!(JpegCompressPublic, do_fancy_downsampling) == 304);
    assert!(std::mem::offset_of!(JpegCompressPublic, smoothing_factor) == 308);
    assert!(std::mem::offset_of!(JpegCompressPublic, dct_method) == 312);
    assert!(std::mem::offset_of!(JpegCompressPublic, restart_interval) == 316);
    assert!(std::mem::offset_of!(JpegCompressPublic, restart_in_rows) == 320);
    assert!(std::mem::offset_of!(JpegCompressPublic, write_JFIF_header) == 324);
    assert!(std::mem::offset_of!(JpegCompressPublic, JFIF_major_version) == 328);
    assert!(std::mem::offset_of!(JpegCompressPublic, JFIF_minor_version) == 329);
    assert!(std::mem::offset_of!(JpegCompressPublic, density_unit) == 330);
    assert!(std::mem::offset_of!(JpegCompressPublic, X_density) == 332);
    assert!(std::mem::offset_of!(JpegCompressPublic, Y_density) == 334);
    assert!(std::mem::offset_of!(JpegCompressPublic, write_Adobe_marker) == 336);
    assert!(std::mem::offset_of!(JpegCompressPublic, next_scanline) == 340);
    assert!(std::mem::offset_of!(JpegCompressPublic, progressive_mode) == 344);
    assert!(std::mem::offset_of!(JpegCompressPublic, max_h_samp_factor) == 348);
    assert!(std::mem::offset_of!(JpegCompressPublic, max_v_samp_factor) == 352);
    assert!(std::mem::offset_of!(JpegCompressPublic, min_DCT_h_scaled_size) == 356);
    assert!(std::mem::offset_of!(JpegCompressPublic, min_DCT_v_scaled_size) == 360);
    assert!(std::mem::offset_of!(JpegCompressPublic, total_iMCU_rows) == 364);
    assert!(std::mem::offset_of!(JpegCompressPublic, comps_in_scan) == 368);
    assert!(std::mem::offset_of!(JpegCompressPublic, cur_comp_info) == 376);
    assert!(std::mem::offset_of!(JpegCompressPublic, MCUs_per_row) == 408);
    assert!(std::mem::offset_of!(JpegCompressPublic, MCU_rows_in_scan) == 412);
    assert!(std::mem::offset_of!(JpegCompressPublic, blocks_in_MCU) == 416);
    assert!(std::mem::offset_of!(JpegCompressPublic, MCU_membership) == 420);
    assert!(std::mem::offset_of!(JpegCompressPublic, Ss) == 460);
    assert!(std::mem::offset_of!(JpegCompressPublic, Se) == 464);
    assert!(std::mem::offset_of!(JpegCompressPublic, Ah) == 468);
    assert!(std::mem::offset_of!(JpegCompressPublic, Al) == 472);
    // --- JPEG_LIB_VERSION >= 80 extensions ----------------------------
    assert!(std::mem::offset_of!(JpegCompressPublic, block_size) == 476);
    assert!(std::mem::offset_of!(JpegCompressPublic, natural_order) == 480);
    assert!(std::mem::offset_of!(JpegCompressPublic, lim_Se) == 488);
    // --- opaque internal pointers ------------------------------------
    assert!(std::mem::offset_of!(JpegCompressPublic, master) == 496);
    assert!(std::mem::offset_of!(JpegCompressPublic, main_ctrl) == 504);
    assert!(std::mem::offset_of!(JpegCompressPublic, prep) == 512);
    assert!(std::mem::offset_of!(JpegCompressPublic, coef) == 520);
    assert!(std::mem::offset_of!(JpegCompressPublic, marker) == 528);
    assert!(std::mem::offset_of!(JpegCompressPublic, cconvert) == 536);
    assert!(std::mem::offset_of!(JpegCompressPublic, downsample) == 544);
    assert!(std::mem::offset_of!(JpegCompressPublic, fdct) == 552);
    assert!(std::mem::offset_of!(JpegCompressPublic, entropy) == 560);
    assert!(std::mem::offset_of!(JpegCompressPublic, script_space) == 568);
    assert!(std::mem::offset_of!(JpegCompressPublic, script_space_size) == 576);
    // Total struct size matches the canonical libjpeg v80 layout (584 B).
    assert!(std::mem::size_of::<JpegCompressPublic>() == 584);
};

/// P4-104: `cinfo.global_state` is a public field, so these constants are ABI.
/// Their values must equal upstream's, and the only way to know that is to read
/// upstream's header rather than to restate its numbers here — a hand-copied
/// list is exactly how `DSTATE_STOPPING` came to be 206 (upstream's
/// `DSTATE_RAW_OK`) instead of 210.
///
/// Unlike `tests/capi_classic_error_codes.rs`, which compiles a C probe because
/// `jerror.h`'s codes come from a *positional*, version-gated enum that cannot
/// be read off safely, these are plain `#define NAME <int>` lines with the
/// value written out. Parsing the header is therefore sufficient here — and it
/// compares against the real Rust constants rather than a table transcribed
/// beside them, which is the transcription step that produced the 206 in the
/// first place.
#[cfg(test)]
mod decompress_state_constant_tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    /// Parse `#define <NAME> <VALUE>` lines out of upstream `jpegint.h`.
    fn upstream_state_constants(header: &Path) -> BTreeMap<String, c_int> {
        let text: String = std::fs::read_to_string(header)
            .unwrap_or_else(|e| panic!("read {}: {e}", header.display()));
        let mut out: BTreeMap<String, c_int> = BTreeMap::new();
        for line in text.lines() {
            let rest: &str = match line.trim().strip_prefix("#define ") {
                Some(rest) => rest,
                None => continue,
            };
            let mut parts = rest.split_whitespace();
            let (Some(name), Some(value)) = (parts.next(), parts.next()) else {
                continue;
            };
            if !(name.starts_with("DSTATE_") || name.starts_with("CSTATE_")) {
                continue;
            }
            let parsed: c_int = value
                .parse()
                .unwrap_or_else(|e| panic!("{name} has non-integer value {value:?}: {e}"));
            out.insert(name.to_string(), parsed);
        }
        out
    }

    fn upstream_jpegint_h() -> Option<PathBuf> {
        // The crate lives at crates/libjpeg-turbo-rs-capi/, so the submodule is
        // two levels up.
        let path: PathBuf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../references/libjpeg-turbo/src/jpegint.h");
        path.exists().then_some(path)
    }

    fn is_ci() -> bool {
        std::env::var("CI")
            .map(|v| !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(false)
    }

    #[test]
    fn every_state_constant_matches_upstream_jpegint_h() {
        let Some(header) = upstream_jpegint_h() else {
            // P4-116 policy: the submodule is guaranteed on CI, so its absence
            // there is a provisioning defect rather than a reason to skip.
            assert!(
                !is_ci(),
                "CI checks out submodules recursively, so references/libjpeg-turbo/src/jpegint.h \
                 must exist"
            );
            eprintln!("SKIP: references/libjpeg-turbo not checked out");
            return;
        };
        let upstream: BTreeMap<String, c_int> = upstream_state_constants(&header);

        // Every constant this shim declares, by upstream's name.
        let ours: [(&str, c_int); 15] = [
            ("CSTATE_START", CSTATE_START),
            ("CSTATE_SCANNING", CSTATE_SCANNING),
            ("CSTATE_RAW_OK", CSTATE_RAW_OK),
            ("CSTATE_WRCOEFS", CSTATE_WRCOEFS),
            ("DSTATE_START", DSTATE_START),
            ("DSTATE_INHEADER", DSTATE_INHEADER),
            ("DSTATE_READY", DSTATE_READY),
            ("DSTATE_PRELOAD", DSTATE_PRELOAD),
            ("DSTATE_PRESCAN", DSTATE_PRESCAN),
            ("DSTATE_SCANNING", DSTATE_SCANNING),
            ("DSTATE_RAW_OK", DSTATE_RAW_OK),
            ("DSTATE_BUFIMAGE", DSTATE_BUFIMAGE),
            ("DSTATE_BUFPOST", DSTATE_BUFPOST),
            ("DSTATE_RDCOEFS", DSTATE_RDCOEFS),
            ("DSTATE_STOPPING", DSTATE_STOPPING),
        ];

        let mut checked: usize = 0;
        for (name, value) in ours {
            let expected: c_int = *upstream.get(name).unwrap_or_else(|| {
                panic!("upstream jpegint.h no longer defines {name}; found {upstream:?}")
            });
            assert_eq!(
                value, expected,
                "{name} must equal upstream's value; a consumer reading \
                 cinfo.global_state compares against upstream's numbering"
            );
            checked += 1;
        }

        // Exact accounting (P4-116): mirroring 15 of upstream's constants while
        // it defines 16 would leave a state we silently do not model.
        assert_eq!(
            checked,
            upstream.len(),
            "upstream defines {} C/DSTATE constants but this shim mirrors {}: {:?}",
            upstream.len(),
            checked,
            upstream.keys().collect::<Vec<_>>()
        );
    }
}

#[cfg(test)]
mod tables_only_tests {
    use super::build_tables_only_datastream;

    /// Walk JPEG markers in `bytes`, returning `(tq_indices, dc_th_indices, ac_th_indices)`
    /// — the set of `Tq` numbers seen across all DQT segments, plus the `Th` numbers
    /// seen across DHT entries split by class (`Tc=0` DC, `Tc=1` AC).
    fn collect_table_indices(bytes: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut tq: Vec<u8> = Vec::new();
        let mut dc_th: Vec<u8> = Vec::new();
        let mut ac_th: Vec<u8> = Vec::new();
        let mut i: usize = 0;
        while i + 1 < bytes.len() {
            assert_eq!(bytes[i], 0xFF, "expected marker prefix at {i}");
            let code: u8 = bytes[i + 1];
            if code == 0xD8 || code == 0xD9 {
                i += 2;
                continue;
            }
            assert!(i + 4 <= bytes.len(), "truncated marker length at {i}");
            let seg_len: usize = ((bytes[i + 2] as usize) << 8) | (bytes[i + 3] as usize);
            assert!(seg_len >= 2 && i + 2 + seg_len <= bytes.len());
            let body: &[u8] = &bytes[i + 4..i + 2 + seg_len];
            match code {
                0xDB => {
                    // DQT: each entry is `Pq:4 | Tq:4`, then 64 (or 128 if Pq=1) bytes.
                    let mut p: usize = 0;
                    while p < body.len() {
                        let pq_tq: u8 = body[p];
                        let pq: u8 = pq_tq >> 4;
                        let tq_idx: u8 = pq_tq & 0x0F;
                        tq.push(tq_idx);
                        let entry_len: usize = if pq == 0 { 65 } else { 129 };
                        p += entry_len;
                    }
                }
                0xC4 => {
                    // DHT: each entry is `Tc:4 | Th:4`, 16 length bytes, then ∑ length values.
                    let mut p: usize = 0;
                    while p < body.len() {
                        let tc_th: u8 = body[p];
                        let tc: u8 = tc_th >> 4;
                        let th_idx: u8 = tc_th & 0x0F;
                        if tc == 0 {
                            dc_th.push(th_idx);
                        } else {
                            ac_th.push(th_idx);
                        }
                        let total_codes: usize =
                            body[p + 1..p + 17].iter().map(|&b| b as usize).sum();
                        p += 17 + total_codes;
                    }
                }
                _ => {}
            }
            i += 2 + seg_len;
        }
        (tq, dc_th, ac_th)
    }

    /// Walks markers and returns whether any DAC (0xCC) marker is present.
    fn has_dac(bytes: &[u8]) -> bool {
        let mut i: usize = 0;
        while i + 1 < bytes.len() {
            if bytes[i] != 0xFF {
                return false;
            }
            let code: u8 = bytes[i + 1];
            if code == 0xD8 || code == 0xD9 {
                i += 2;
                continue;
            }
            if i + 4 > bytes.len() {
                return false;
            }
            if code == 0xCC {
                return true;
            }
            let seg_len: usize = ((bytes[i + 2] as usize) << 8) | (bytes[i + 3] as usize);
            i += 2 + seg_len;
        }
        false
    }

    /// Walks markers and returns whether any DHT (0xC4) marker is present.
    fn has_dht(bytes: &[u8]) -> bool {
        let mut i: usize = 0;
        while i + 1 < bytes.len() {
            if bytes[i] != 0xFF {
                return false;
            }
            let code: u8 = bytes[i + 1];
            if code == 0xD8 || code == 0xD9 {
                i += 2;
                continue;
            }
            if i + 4 > bytes.len() {
                return false;
            }
            if code == 0xC4 {
                return true;
            }
            let seg_len: usize = ((bytes[i + 2] as usize) << 8) | (bytes[i + 3] as usize);
            i += 2 + seg_len;
        }
        false
    }

    #[test]
    fn huffman_datastream_emits_both_quant_and_all_huffman_tables() {
        let bytes: Vec<u8> = build_tables_only_datastream(75, /*arith=*/ false);
        assert_eq!(&bytes[..2], &[0xFF, 0xD8], "stream must begin with SOI");
        assert_eq!(
            &bytes[bytes.len() - 2..],
            &[0xFF, 0xD9],
            "stream must end with EOI"
        );
        let (tq, dc_th, ac_th) = collect_table_indices(&bytes);
        assert!(tq.contains(&0), "DQT[Tq=0] (luma) missing: {tq:?}");
        assert!(tq.contains(&1), "DQT[Tq=1] (chroma) missing: {tq:?}");
        assert!(dc_th.contains(&0), "DHT[Tc=0,Th=0] (DC luma) missing");
        assert!(dc_th.contains(&1), "DHT[Tc=0,Th=1] (DC chroma) missing");
        assert!(ac_th.contains(&0), "DHT[Tc=1,Th=0] (AC luma) missing");
        assert!(ac_th.contains(&1), "DHT[Tc=1,Th=1] (AC chroma) missing");
        assert!(
            !has_dac(&bytes),
            "Huffman tables-only stream must not contain DAC"
        );
    }

    #[test]
    fn arithmetic_datastream_omits_dht_and_dac() {
        // Upstream `jcmarker.c::write_tables_only` for arithmetic mode
        // emits SOI + DQT + EOI only. DHT is skipped (not the entropy
        // mode) and DAC is *not* emitted here either — DAC accompanies
        // the scan header in the abbreviated body stream, not this
        // tables-only datastream.
        let bytes: Vec<u8> = build_tables_only_datastream(75, /*arith=*/ true);
        assert_eq!(&bytes[..2], &[0xFF, 0xD8], "stream must begin with SOI");
        assert_eq!(
            &bytes[bytes.len() - 2..],
            &[0xFF, 0xD9],
            "stream must end with EOI"
        );
        let (tq, _, _) = collect_table_indices(&bytes);
        assert!(tq.contains(&0), "DQT[Tq=0] (luma) missing: {tq:?}");
        assert!(tq.contains(&1), "DQT[Tq=1] (chroma) missing: {tq:?}");
        assert!(
            !has_dht(&bytes),
            "arithmetic tables-only stream must not contain DHT"
        );
        assert!(
            !has_dac(&bytes),
            "arithmetic tables-only stream must not contain DAC \
             (DAC is emitted later with the scan header, not here)"
        );
    }

    #[test]
    fn datastream_well_formed_at_quality_extremes() {
        for q in [1u8, 50, 100] {
            for arith in [false, true] {
                let bytes: Vec<u8> = build_tables_only_datastream(q, arith);
                assert_eq!(
                    &bytes[..2],
                    &[0xFF, 0xD8],
                    "SOI missing at quality {q}, arith={arith}"
                );
                assert_eq!(
                    &bytes[bytes.len() - 2..],
                    &[0xFF, 0xD9],
                    "EOI missing at quality {q}, arith={arith}"
                );
                let (tq, _, _) = collect_table_indices(&bytes);
                assert!(
                    tq.contains(&0) && tq.contains(&1),
                    "missing quant tables at quality {q}, arith={arith}: {tq:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod marker_scan_tests {
    use super::{find_first_sos, scan_next_boundary, MarkerBoundary};

    /// Build a length-bearing marker segment: `FF <code> <len:2> <payload>`,
    /// where the 2-byte length counts itself + payload.
    fn seg(code: u8, payload: &[u8]) -> Vec<u8> {
        let len: usize = payload.len() + 2;
        let mut v: Vec<u8> = vec![0xFF, code, (len >> 8) as u8, (len & 0xFF) as u8];
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn first_sos_on_minimal_baseline() {
        let mut j: Vec<u8> = vec![0xFF, 0xD8]; // SOI
        j.extend(seg(0xDB, &[0u8; 65])); // DQT
        j.extend(seg(0xC0, &[0u8; 15])); // SOF0
        j.extend(seg(0xC4, &[0u8; 20])); // DHT
        j.extend(seg(0xDA, &[0u8; 8])); // SOS header
        let entropy_start: usize = j.len();
        // Entropy with a stuffed FF (FF 00) then EOI.
        j.extend_from_slice(&[0x12, 0x34, 0xFF, 0x00, 0x56]);
        j.extend_from_slice(&[0xFF, 0xD9]); // EOI
        assert_eq!(find_first_sos(&j), Some(entropy_start));
        // From the entropy start, the next boundary is EOI at end-of-buffer.
        assert_eq!(
            scan_next_boundary(&j, entropy_start),
            MarkerBoundary::Eoi(j.len())
        );
    }

    #[test]
    fn boundary_skips_restart_and_stuffing() {
        let mut j: Vec<u8> = vec![0xFF, 0xD8];
        j.extend(seg(0xDA, &[0u8; 8]));
        let entropy_start: usize = j.len();
        // entropy: literal data, stuffed FF, restart marker D2, more data, EOI
        j.extend_from_slice(&[0xAB, 0xFF, 0x00, 0xCD, 0xFF, 0xD2, 0xEF]);
        j.extend_from_slice(&[0xFF, 0xD9]);
        assert_eq!(
            scan_next_boundary(&j, entropy_start),
            MarkerBoundary::Eoi(j.len())
        );
    }

    #[test]
    fn two_scan_progressive_walks_each_boundary() {
        let mut j: Vec<u8> = vec![0xFF, 0xD8];
        j.extend(seg(0xC2, &[0u8; 15])); // SOF2 (progressive)
        j.extend(seg(0xC4, &[0u8; 20])); // DHT
        j.extend(seg(0xDA, &[0u8; 8])); // SOS #1
        let e1: usize = j.len();
        j.extend_from_slice(&[0x11, 0x22, 0xFF, 0x00]); // scan-1 entropy
                                                        // Inter-scan DHT, then SOS #2.
        j.extend(seg(0xC4, &[0u8; 20]));
        j.extend(seg(0xDA, &[0u8; 8])); // SOS #2
        let e2: usize = j.len();
        j.extend_from_slice(&[0x33, 0x44]); // scan-2 entropy
        j.extend_from_slice(&[0xFF, 0xD9]); // EOI
        assert_eq!(find_first_sos(&j), Some(e1));
        // From scan-1 entropy, skip the inter-scan DHT and reach SOS #2.
        assert_eq!(scan_next_boundary(&j, e1), MarkerBoundary::Sos(e2));
        // From scan-2 entropy, reach EOI.
        assert_eq!(scan_next_boundary(&j, e2), MarkerBoundary::Eoi(j.len()));
    }

    #[test]
    fn boundary_skips_tem_marker() {
        // A TEM marker (FF 01) is parameterless; the scanner must skip it like a
        // restart marker rather than reading the next bytes as a bogus length.
        let mut j: Vec<u8> = vec![0xFF, 0xD8];
        j.extend(seg(0xDA, &[0u8; 8]));
        let entropy_start: usize = j.len();
        j.extend_from_slice(&[0xAB, 0xFF, 0x01, 0xCD]); // entropy with a TEM
        j.extend_from_slice(&[0xFF, 0xD9]);
        assert_eq!(
            scan_next_boundary(&j, entropy_start),
            MarkerBoundary::Eoi(j.len())
        );
    }

    #[test]
    fn tables_only_has_no_sos() {
        let mut j: Vec<u8> = vec![0xFF, 0xD8];
        j.extend(seg(0xDB, &[0u8; 65])); // DQT
        j.extend(seg(0xC4, &[0u8; 20])); // DHT
        j.extend_from_slice(&[0xFF, 0xD9]); // EOI, no SOS
        assert_eq!(find_first_sos(&j), None);
    }

    #[test]
    fn truncated_sos_header_needs_more() {
        let mut j: Vec<u8> = vec![0xFF, 0xD8];
        j.extend(seg(0xC0, &[0u8; 15]));
        // SOS marker claiming an 8-byte segment but only 3 bytes present.
        j.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01]);
        assert_eq!(find_first_sos(&j), None);
    }

    #[test]
    fn unterminated_entropy_needs_more() {
        let mut j: Vec<u8> = vec![0xFF, 0xD8];
        j.extend(seg(0xDA, &[0u8; 8]));
        let entropy_start: usize = j.len();
        j.extend_from_slice(&[0x12, 0x34, 0x56]); // no marker terminates it
        assert!(matches!(
            scan_next_boundary(&j, entropy_start),
            MarkerBoundary::NeedMore(_)
        ));
    }

    #[test]
    fn needmore_resume_offset_avoids_rescan() {
        // The resume offset returned with NeedMore must let a caller continue
        // scanning newly-appended bytes without rescanning from the start.
        let mut j: Vec<u8> = vec![0xFF, 0xD8];
        j.extend(seg(0xDA, &[0u8; 8]));
        let entropy_start: usize = j.len();
        j.extend_from_slice(&[0x11, 0x22, 0x33]); // entropy, no terminator yet
        let resume: usize = match scan_next_boundary(&j, entropy_start) {
            MarkerBoundary::NeedMore(r) => r,
            other => panic!("expected NeedMore, got {other:?}"),
        };
        // Resume must not have rewound before the bytes already scanned.
        assert!(resume >= entropy_start && resume <= j.len());
        // Append an EOI; scanning from the resume offset must still find it.
        j.extend_from_slice(&[0xFF, 0xD9]);
        assert_eq!(scan_next_boundary(&j, resume), MarkerBoundary::Eoi(j.len()));
    }

    #[test]
    fn not_a_jpeg_returns_none() {
        assert_eq!(find_first_sos(&[0x00, 0x01, 0x02]), None);
        assert_eq!(find_first_sos(&[0xFF]), None);
        assert_eq!(find_first_sos(&[]), None);
    }
}

#[cfg(test)]
mod common_prefix_tests {
    use super::*;

    /// `jpeg_destroy` / `jpeg_abort` read `mem` before they know which struct
    /// they were handed, so the offset must be identical in both. It is, via
    /// the `jpeg_common_fields` prefix — but nothing in the type system says
    /// so, and a field reordered into that prefix would silently move it.
    #[test]
    fn common_mem_offset_is_shared() {
        assert_eq!(
            std::mem::offset_of!(JpegDecompressPublic, mem),
            std::mem::offset_of!(JpegCompressPublic, mem),
            "`mem` must sit at the same offset in both public structs"
        );
        assert_eq!(
            COMMON_MEM_OFFSET,
            std::mem::offset_of!(JpegCompressPublic, mem)
        );
    }

    /// The same for `err`, which every raise path reads at offset 0.
    #[test]
    fn common_err_offset_is_zero_in_both() {
        assert_eq!(std::mem::offset_of!(JpegDecompressPublic, err), 0);
        assert_eq!(std::mem::offset_of!(JpegCompressPublic, err), 0);
    }
}

#[cfg(test)]
mod raw_copy_extent_tests {
    use super::raw_copy_extents;

    /// P4-195 (#615): the manual's 101x101 4:2:0 example. The cached planes
    /// are MCU-aligned (112 / 56); `libjpeg.txt` sizes Y to 13 blocks (104)
    /// and Cb/Cr to 7 (56).
    #[test]
    fn manual_example_4_2_0_is_block_aligned_not_mcu_aligned() {
        assert_eq!(
            raw_copy_extents(101, 101, &[112, 56, 56], &[112, 56, 56]),
            vec![(104, 104), (56, 56), (56, 56)]
        );
    }

    /// A luma ratio of 4 (4:1:1): 13 of 16 Y blocks across, all 4 chroma
    /// blocks real, and no vertical padding at all.
    #[test]
    fn four_to_one_horizontal_ratio() {
        assert_eq!(
            raw_copy_extents(101, 101, &[128, 32, 32], &[104, 104, 104]),
            vec![(104, 104), (32, 104), (32, 104)]
        );
    }

    /// `testorig.jpg`'s geometry (227x149 4:2:0): the axes pad differently,
    /// 232 of 240 Y columns and 152 of 160 Y rows.
    #[test]
    fn unequal_axes_round_independently() {
        assert_eq!(
            raw_copy_extents(227, 149, &[240, 120, 120], &[160, 80, 80]),
            vec![(232, 152), (120, 80), (120, 80)]
        );
    }

    #[test]
    fn grayscale_and_empty() {
        assert_eq!(raw_copy_extents(101, 101, &[104], &[104]), vec![(104, 104)]);
        assert_eq!(
            raw_copy_extents(0, 0, &[], &[]),
            Vec::<(usize, usize)>::new()
        );
    }
}

#[cfg(test)]
mod stdio_window_tests {
    use super::*;

    /// A private state whose stdio buffer holds `window` as the published,
    /// unconsumed window, with `remainder` read past it.
    fn private_with_window(window: &[u8], remainder: &[u8]) -> DecompressPrivate {
        let mut backing: Box<[u8; STDIO_INPUT_BUF_SIZE]> = Box::new([0u8; STDIO_INPUT_BUF_SIZE]);
        backing[..window.len()].copy_from_slice(window);
        let mut state: DecompressPrivate = DecompressPrivate::default();
        // `Drop` frees the backing with the same `Box` type.
        state.stdio_fill_backing = Box::into_raw(backing) as *mut u8;
        state.source_mgr = Some(PublishedBox::new(JpegSourceMgr {
            next_input_byte: state.stdio_fill_backing as *const u8,
            bytes_in_buffer: window.len(),
            init_source: None,
            fill_input_buffer: None,
            skip_input_data: None,
            resync_to_restart: None,
            term_source: None,
        }));
        state.stdio_remainder = remainder.to_vec();
        state
    }

    /// #742 review: the drain takes the window and the remainder in stream
    /// order and leaves neither behind, so a header retried after a failed
    /// drain (the 256 MiB cap, whose error arm needs a 256 MiB stream to
    /// reach) cannot parse the window's bytes a second time.
    #[test]
    fn taking_the_unread_stdio_input_consumes_the_window() {
        let window: &[u8] = &[0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43];
        let remainder: &[u8] = &[0x00, 0x08, 0x06];
        let mut state: DecompressPrivate = private_with_window(window, remainder);

        assert_eq!(
            take_unconsumed_stdio_input(&mut state),
            [window, remainder].concat()
        );
        let mgr: *const JpegSourceMgr = state.source_mgr.as_ref().expect("manager").as_ptr();
        // SAFETY: the manager `private_with_window` installed, still live.
        let (bytes_in_buffer, next_input_byte): (usize, *const u8) =
            unsafe { ((*mgr).bytes_in_buffer, (*mgr).next_input_byte) };
        assert_eq!(bytes_in_buffer, 0, "the window is consumed");
        assert_eq!(
            next_input_byte,
            state.stdio_fill_backing.wrapping_add(window.len()) as *const u8,
            "past the bytes taken, as a reader that consumed them leaves it"
        );
        assert!(
            take_unconsumed_stdio_input(&mut state).is_empty(),
            "a second take finds nothing left"
        );
    }

    /// #742 review: a window is over the drained buffer only when all of
    /// its bytes are. At synthetic addresses, so the adjacent-allocation
    /// case needs no allocator cooperation.
    #[test]
    fn a_window_is_within_a_buffer_only_if_all_its_bytes_are() {
        let (start, len): (usize, usize) = (0x1000, 0x100);
        assert!(window_within(start, len, start, len), "the whole buffer");
        assert!(window_within(start, len, start + 0x80, 0x80), "its tail");
        assert!(
            window_within(start, len, start + len, 0),
            "a fully consumed window, one past the end"
        );
        assert!(
            !window_within(start, len, start + len, 64),
            "a filled window in the next allocation, starting one past the end"
        );
        assert!(
            !window_within(start, len, start + 0x80, 0x81),
            "runs past the end"
        );
        assert!(!window_within(start, len, start - 1, 0), "before the start");
        assert!(
            !window_within(start, len, start + 1, usize::MAX),
            "length overflow"
        );
    }
}

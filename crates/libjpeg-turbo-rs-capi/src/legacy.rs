//! Legacy TurboJPEG 1.x / 2.x aliases.
//!
//! These are thin wrappers that forward to the canonical TJ3 surface
//! implemented elsewhere in this crate. The goal is binary
//! compatibility with existing C clients (Pillow 10.x, ImageMagick
//! 7.x, stock djpeg/cjpeg shims) that still link against the pre-3.0
//! symbol set.
//!
//! Entry points covered:
//! - `tjInitCompress`, `tjInitDecompress`, `tjInitTransform`
//! - `tjDestroy`
//! - `tjCompress2`
//! - `tjDecompress2` — chooses the scaling factor that makes the image fit
//!   the caller's `width` x `height` and sets it on the handle, then decodes
//!   as `tj3Decompress8` does
//! - `tjDecompressHeader3`
//! - `tjTransform`
//! - `tjEncodeYUV3`, `tjDecodeYUV` — forward to `tj3EncodeYUV8` /
//!   `tj3DecodeYUV8` after setting `TJPARAM_SUBSAMP` from `subsamp`
//!   and propagating legacy `flags` (`TJFLAG_BOTTOMUP`, `TJFLAG_FASTDCT`,
//!   `TJFLAG_PROGRESSIVE`, and on the decode side the others that upstream
//!   maps) onto their `TJPARAM_*` counterparts via
//!   `process_legacy_*_flags`, mirroring upstream
//!   `turbojpeg.c::processFlags`. The 4th arg of `tjEncodeYUV3` is
//!   `pitch` (input row stride; `0` = tight `width * bpp`), per
//!   the upstream ABI — it is **not** YUV alignment. The dedicated
//!   `align` argument controls YUV plane row alignment.
//! - `tjBufSize`, `tjBufSizeYUV2`, `tjPlaneSizeYUV`, `tjPlaneWidth`,
//!   `tjPlaneHeight`
//! - `tjLoadImage`, `tjSaveImage` — handle-less (per upstream
//!   `turbojpeg.h` legacy 2.x ABI). Allocate a temporary `tjhandle`,
//!   set `TJPARAM_BOTTOMUP` from `flags & TJFLAG_BOTTOMUP`, delegate
//!   to `tj3LoadImage8` / `tj3SaveImage8`, and copy the temp
//!   handle's last error into the calling thread's no-handle error
//!   string before destroying it (so `tjGetErrorStr2(NULL)` works).
//! - `tjGetErrorStr2`

use std::ffi::{c_char, c_int, c_void};

use libjpeg_turbo_rs::tj3::{FrameInfo, TjHandle, TjParam};
use libjpeg_turbo_rs::{calc_jpeg_dimensions, ScalingFactor, Subsampling};

use crate::compress::tj3Compress8;
use crate::decompress::decompress8_within;
use crate::header::{tj3DecompressHeader, TjRegion};
use crate::tj3::{tj3Destroy, tj3GetErrorStr, tj3Init, tj3Set, with_handle, TJERR_FATAL};
use crate::transform::{tj3Transform, TjTransform};

// --- TJINIT values (matching turbojpeg.h `enum TJINIT`) ---
const TJINIT_COMPRESS: c_int = 0;
const TJINIT_DECOMPRESS: c_int = 1;
const TJINIT_TRANSFORM: c_int = 2;

// --- TJPARAM identifiers we drive from the legacy surface ---
/// `turbojpeg.h:2793`. Upstream's `processFlags` maps this to the instance's
/// `noRealloc` for every operation, not only compression (`turbojpeg.c:552`).
const TJFLAG_NOREALLOC: c_int = 1024;
/// The TJ3 parameter the legacy flag maps to.
const TJPARAM_NOREALLOC: c_int = 2;
const TJPARAM_QUALITY: c_int = 3;
const TJPARAM_SUBSAMP: c_int = 4;

// ---------------------------------------------------------------------------
// Init / Destroy
// ---------------------------------------------------------------------------

/// `tjInitCompress()` — legacy compress-only initializer.
#[no_mangle]
pub extern "C" fn tjInitCompress() -> *mut c_void {
    crate::unwind_guard!(std::ptr::null_mut(), { tj3Init(TJINIT_COMPRESS) })
}

/// `tjInitDecompress()` — legacy decompress-only initializer.
#[no_mangle]
pub extern "C" fn tjInitDecompress() -> *mut c_void {
    crate::unwind_guard!(std::ptr::null_mut(), { tj3Init(TJINIT_DECOMPRESS) })
}

/// `tjInitTransform()` — legacy transform initializer.
///
/// In TurboJPEG 3, `TJINIT_TRANSFORM` already grants both compress and
/// decompress capabilities (see `tj3InitVersion` in `turbojpeg.c`), so
/// we just forward the single enum value.
#[no_mangle]
pub extern "C" fn tjInitTransform() -> *mut c_void {
    crate::unwind_guard!(std::ptr::null_mut(), { tj3Init(TJINIT_TRANSFORM) })
}

/// `tjDestroy(handle)` — `tj3Destroy`, after resetting the calling thread's
/// "No error" string as upstream's resets the thread's `errStr`
/// (`turbojpeg.c:668`), so a caller's edit to the string `tj3GetErrorStr`
/// returned for a handle with no current error does not reach a later handle.
/// The no-handle string is not reset yet, and `tjDestroy(NULL)` returns 0
/// without an error, where upstream returns -1 (P4-315).
///
/// # Safety
///
/// Forwards `handle` to [`tj3Destroy`] unchanged, so it carries that
/// function's obligation: NULL or a live handle from `tjInit*`/`tj3Init`,
/// never one already destroyed, and no concurrent call using the same handle.
/// For a non-NULL `handle` it also rewrites the calling thread's "No error"
/// string, which `tj3GetErrorStr` returns for *every* handle on the thread
/// with no current error. So no `&CStr` (or other Rust reference) to that
/// string, from any handle, may be live across the call, and no other thread
/// may read it during the call; `tj3GetErrorStr` states the same rule.
#[no_mangle]
pub unsafe extern "C" fn tjDestroy(handle: *mut c_void) -> c_int {
    crate::unwind_guard!(-1, {
        if !handle.is_null() {
            crate::error_str::reset_no_current_error();
        }
        // SAFETY: the caller's obligation, restated on this function and
        // discharged unchanged — `handle` is theirs, not one we constructed.
        unsafe { tj3Destroy(handle) };
        0
    })
}

// ---------------------------------------------------------------------------
// Compress / Decompress
// ---------------------------------------------------------------------------

/// `tjCompress2(handle, srcBuf, width, pitch, height, pixelFormat,
///              jpegBuf, jpegSize, jpegSubsamp, jpegQual, flags)`.
///
/// Matches the 2.x signature: `jpegSize` is a `unsigned long *` — we
/// accept `*mut usize` (64-bit on modern targets). Of `flags`, only
/// `TJFLAG_NOREALLOC` is honoured — it maps to `TJPARAM_NOREALLOC`, which
/// decides whether `*jpeg_buf` is written in place or replaced and freed
/// (P4-145). The rest are ignored; TJ3 uses explicit parameters instead.
///
/// # Safety
///
/// C ABI entry point. `handle`, `src_buf`, `jpeg_buf`, `jpeg_size` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tjCompress2(
    handle: *mut c_void,
    src_buf: *const u8,
    width: c_int,
    pitch: c_int,
    height: c_int,
    pixel_format: c_int,
    jpeg_buf: *mut *mut u8,
    jpeg_size: *mut usize,
    jpeg_subsamp: c_int,
    jpeg_qual: c_int,
    flags: c_int,
) -> c_int {
    crate::unwind_guard!(-1, {
        // `TJFLAG_NOREALLOC` must reach the TJ3 parameter, because that is what
        // `tj3Compress8` reads. Discarding it silently made a legacy caller's
        // pre-allocated buffer eligible for `free()` — harmless while
        // `tj3Compress8` merely leaked the prior pointer, and an invalid free
        // for caller-owned storage once P4-145 made that path release it.
        // Validate *before* touching instance state. Upstream rejects a NULL
        // `jpegSize` and out-of-range quality/subsampling with "Invalid
        // argument" before `processFlags` runs (`turbojpeg.c:1277-1283`), and
        // the ordering is observable: setting `TJPARAM_NOREALLOC` and then
        // failing would leave the handle's ownership behaviour changed by a
        // call that returned -1, so the *next* call could free caller-owned
        // storage.
        if jpeg_size.is_null() {
            // Report it *on the handle*. A bare `-1` leaves
            // `tjGetErrorStr2(handle)` saying "No error", where upstream says
            // `tjCompress2(): Invalid argument`; writing only the no-handle error
            // string is just as wrong, since a caller with a handle reads the
            // handle's message.
            // SAFETY: `with_handle` NULL-checks the handle itself.
            let _ = unsafe {
                with_handle(handle, |inst: &mut crate::tj3::TjInstance| -> c_int {
                    inst.set_error("tjCompress2: Invalid argument", crate::tj3::TJERR_FATAL);
                    -1
                })
            };
            return -1;
        }
        // Subsampling and quality are set via TJ3 parameters before the
        // actual compress call; both reject out-of-range values.
        if unsafe { tj3Set(handle, TJPARAM_QUALITY, jpeg_qual) } != 0 {
            return -1;
        }
        if unsafe { tj3Set(handle, TJPARAM_SUBSAMP, jpeg_subsamp) } != 0 {
            return -1;
        }
        // `TJFLAG_NOREALLOC` must reach the TJ3 parameter, because that is what
        // `tj3Compress8` reads. Discarding it silently made a legacy caller's
        // pre-allocated buffer eligible for `free()` — harmless while
        // `tj3Compress8` merely leaked the prior pointer, and an invalid free
        // for caller-owned storage once P4-145 made that path release it.
        let norealloc: bool = (flags & TJFLAG_NOREALLOC) != 0;
        if unsafe { tj3Set(handle, TJPARAM_NOREALLOC, norealloc as c_int) } != 0 {
            return -1;
        }
        // The two APIs disagree about what the size slot *means*, and the
        // difference only shows under NOREALLOC. In TJ3 it is an input
        // capacity; in the legacy API it is an **output only** — a caller that
        // sized its buffer with `tjBufSize()` is entitled to leave `*jpegSize`
        // at zero. Forwarding the slot directly turned a valid legacy call
        // into "buffer too small".
        //
        // Upstream resolves it the same way: `size = *jpegSize;` then, under
        // NOREALLOC, `size = tj3JPEGBufSize(width, height, subsamp)`
        // (`turbojpeg.c:1285-1287`) — the worst case the caller was told to
        // allocate.
        // SAFETY: non-NULL, checked above.
        let mut size: usize = unsafe { *jpeg_size };
        if norealloc {
            size = crate::bufsize::tj3JPEGBufSize(width, height, jpeg_subsamp);
        }
        let rc: c_int = unsafe {
            tj3Compress8(
                handle,
                src_buf,
                width,
                pitch,
                height,
                pixel_format,
                jpeg_buf,
                &mut size,
            )
        };
        // Unconditional, as upstream's `*jpegSize = (unsigned long)size;` is:
        // the legacy slot is an output.
        // SAFETY: non-NULL (checked above) and writable per the contract.
        unsafe { *jpeg_size = size };
        rc
    })
}

/// `tjDecompress2(handle, jpegBuf, jpegSize, dstBuf, width, pitch,
///                height, pixelFormat, flags)`.
///
/// `width` and `height` are the size of the caller's buffer, 0 for the
/// image's own. The image is decoded with the first of the
/// `tj3GetScalingFactors` factors, which run from 2/1 down to 1/8, whose
/// result fits into both. When none fits, or when the frame is lossless and
/// the first that fits is not the image's size, nothing is written and the
/// result is -1 (`turbojpeg.c:2121-2170`). A size larger than the image
/// therefore enlarges it, as it does upstream.
///
/// As upstream, the call leaves the factor and the parameters that `flags`
/// stand for on the handle, and removes the cropping region.
///
/// # Safety
///
/// C ABI entry point. `handle`, `jpeg_buf`, `dst_buf` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tjDecompress2(
    handle: *mut c_void,
    jpeg_buf: *const u8,
    jpeg_size: usize,
    dst_buf: *mut u8,
    width: c_int,
    pitch: c_int,
    height: c_int,
    pixel_format: c_int,
    flags: c_int,
) -> c_int {
    crate::unwind_guard!(-1, {
        let choose_factor = |inst: &mut crate::tj3::TjInstance| -> Option<FittingFactor> {
            let (Ok(width), Ok(height)) = (usize::try_from(width), usize::try_from(height)) else {
                inst.set_error("tjDecompress2(): Invalid argument", TJERR_FATAL);
                return None;
            };
            if jpeg_buf.is_null() || jpeg_size == 0 {
                inst.set_error("tjDecompress2(): Invalid argument", TJERR_FATAL);
                return None;
            }
            // SAFETY: caller guarantees `jpeg_buf` is valid for `jpeg_size` bytes.
            let jpeg: &[u8] = unsafe { std::slice::from_raw_parts(jpeg_buf, jpeg_size) };
            match factor_that_fits(jpeg, width, height) {
                Ok(fitting) => Some(fitting),
                Err(refusal) => {
                    inst.set_error(format!("tjDecompress2(): {refusal}"), TJERR_FATAL);
                    None
                }
            }
        };
        // SAFETY: `with_handle` NULL-checks; the caller owns handle validity
        // and exclusivity per its contract.
        let Some(Some(fitting)) = (unsafe { with_handle(handle, choose_factor) }) else {
            return -1;
        };

        // The handle is changed only now, and before the decode, in
        // upstream's order (`turbojpeg.c:2155-2161`): a refusal above leaves
        // it alone, and a decode that fails has changed it.
        process_legacy_decompress_flags(handle, flags);
        // SAFETY: as above.
        let applied: Option<bool> = unsafe {
            with_handle(handle, |inst: &mut crate::tj3::TjInstance| -> bool {
                inst.inner.set_cropping_region(None);
                inst.inner
                    .set_scaling_factor(fitting.factor.num(), fitting.factor.denom())
                    .is_ok()
            })
        };
        if applied != Some(true) {
            return -1;
        }
        // SAFETY: the caller's contract for the pointers, passed on.
        unsafe {
            decompress8_within(
                handle,
                jpeg_buf,
                jpeg_size,
                dst_buf,
                pitch,
                pixel_format,
                Some(fitting.bounds),
            )
        }
    })
}

/// What [`factor_that_fits`] found: the factor, and the size of the buffer it
/// was chosen for, with the image's own size in place of a 0.
struct FittingFactor {
    factor: ScalingFactor,
    bounds: (usize, usize),
}

/// The scaling factor `tjDecompress2` decodes `jpeg` with to stay inside
/// `width` x `height`, or the text of its refusal (`turbojpeg.c:2135-2153`).
fn factor_that_fits(jpeg: &[u8], width: usize, height: usize) -> Result<FittingFactor, String> {
    // Upstream reads the header here without `setDecompParameters`, so the
    // caller's handle publishes nothing until the decode reads it again. A
    // handle of our own does the same. It has no use for an ICC profile.
    let mut probe: TjHandle = TjHandle::new();
    probe
        .set(TjParam::SaveMarkers, 0)
        .map_err(|error| error.to_string())?;
    let frame: FrameInfo = probe
        .decompress_header_info(jpeg)
        .map_err(|error| error.to_string())?;
    let bounds: (usize, usize) = (
        if width == 0 { frame.width } else { width },
        if height == 0 { frame.height } else { height },
    );
    let scaled = |factor: &ScalingFactor| -> (usize, usize) {
        (
            factor.scale_dim(frame.width),
            factor.scale_dim(frame.height),
        )
    };
    let factor: ScalingFactor = ScalingFactor::SUPPORTED
        .into_iter()
        .find(|factor: &ScalingFactor| {
            let (scaled_width, scaled_height): (usize, usize) = scaled(factor);
            scaled_width <= bounds.0 && scaled_height <= bounds.1
        })
        .ok_or("Could not scale down to desired image dimensions")?;
    // A lossless decode ignores the factor and returns the whole image.
    if probe.get(TjParam::Lossless) != 0 && scaled(&factor) != (frame.width, frame.height) {
        return Err("Cannot use decompression scaling with lossless JPEG images".into());
    }
    Ok(FittingFactor { factor, bounds })
}

/// `tjDecompressHeader3(handle, jpegBuf, jpegSize, width, height,
///                      jpegSubsamp, jpegColorspace)`.
///
/// TJ3 reads these values via `tj3Get`; the legacy entry point
/// populates caller-provided out-pointers.
///
/// # Safety
///
/// C ABI entry point. `handle`, `jpeg_buf`, `width`, `height`, `jpeg_subsamp`, `jpeg_colorspace` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tjDecompressHeader3(
    handle: *mut c_void,
    jpeg_buf: *const u8,
    jpeg_size: usize,
    width: *mut c_int,
    height: *mut c_int,
    jpeg_subsamp: *mut c_int,
    jpeg_colorspace: *mut c_int,
) -> c_int {
    crate::unwind_guard!(-1, {
        let rc: c_int = unsafe { tj3DecompressHeader(handle, jpeg_buf, jpeg_size) };
        if rc != 0 {
            return -1;
        }

        let body = |inst: &mut crate::tj3::TjInstance| -> c_int {
            // SAFETY: out-pointers are optional per the C contract — skip if NULL.
            unsafe {
                use libjpeg_turbo_rs::tj3::TjParam;
                if !width.is_null() {
                    *width = inst.inner.get(TjParam::Width);
                }
                if !height.is_null() {
                    *height = inst.inner.get(TjParam::Height);
                }
                if !jpeg_subsamp.is_null() {
                    *jpeg_subsamp = inst.inner.get(TjParam::Subsampling);
                }
                if !jpeg_colorspace.is_null() {
                    *jpeg_colorspace = inst.inner.get(TjParam::ColorSpace);
                }
            }
            0
        };

        // SAFETY: `with_handle` NULL-checks; the caller owns handle validity
        // and exclusivity per its contract.
        unsafe { with_handle(handle, body) }.unwrap_or(-1)
    })
}

// ---------------------------------------------------------------------------
// Transform
// ---------------------------------------------------------------------------

/// `tjTransform(handle, jpegBuf, jpegSize, n, dstBufs, dstSizes,
///              transforms, flags)`.
///
/// Of `flags`, only `TJFLAG_NOREALLOC` is honoured — it maps to
/// `TJPARAM_NOREALLOC`, which decides whether each `dst_bufs[i]` is written in
/// place or replaced and freed (P4-145). The rest are ignored; TJ3 drives
/// options through `TJPARAM_*` on the handle.
///
/// `dst_sizes` are **outputs**, as in upstream. A caller that sized its
/// destinations with `tjTransformBufSize()` may leave them at zero: under
/// `TJFLAG_NOREALLOC` each slot is filled from the transformed image's
/// geometry before the call and overwritten with the produced size afterwards
/// (P4-151), matching `turbojpeg.c:3133-3147`. Without the flag they are
/// forwarded unchanged, since the reallocating path derives its own capacity.
///
/// The substituted capacity comes from geometry alone — never from metadata —
/// so it cannot exceed the buffer a `tjTransformBufSize()`-sized allocation
/// describes.
///
/// On a handle whose earlier batches never registered marker processors,
/// `TJFLAG_NOREALLOC` also drops **every** marker, ICC included, reproducing
/// the ordering quirk that pre-read causes upstream (P4-156). A warm handle,
/// the flag-free path and `tj3Transform` all copy markers. Otherwise identical
/// to `tj3Transform`.
///
/// # Safety
///
/// C ABI entry point. `handle`, `jpeg_buf`, `dst_bufs`, `dst_sizes`, `transforms` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tjTransform(
    handle: *mut c_void,
    jpeg_buf: *const u8,
    jpeg_size: usize,
    n: c_int,
    dst_bufs: *mut *mut u8,
    dst_sizes: *mut usize,
    transforms: *const TjTransform,
    flags: c_int,
) -> c_int {
    crate::unwind_guard!(-1, {
        // Validate before mutating instance state, as in `tjCompress2`.
        if n <= 0 || dst_bufs.is_null() || dst_sizes.is_null() || transforms.is_null() {
            // On the handle, as above.
            // SAFETY: `with_handle` NULL-checks the handle itself.
            let _ = unsafe {
                with_handle(handle, |inst: &mut crate::tj3::TjInstance| -> c_int {
                    inst.set_error("tjTransform: Invalid argument", crate::tj3::TJERR_FATAL);
                    -1
                })
            };
            return -1;
        }

        // As in `tjCompress2`: the destination slots are freed only when the
        // parameter is unset, so the legacy flag has to reach it.
        let norealloc: bool = (flags & TJFLAG_NOREALLOC) != 0;
        if unsafe { tj3Set(handle, TJPARAM_NOREALLOC, norealloc as c_int) } != 0 {
            return -1;
        }

        // The legacy `dstSizes` are *outputs*, so a caller that sized its
        // buffers with `tjTransformBufSize()` may leave them at zero — and TJ3
        // reads that slot as a capacity. Upstream bridges the gap by filling a
        // temporary array with each transformed image's worst case
        // (`turbojpeg.c:3133-3147`) and copying the real sizes back afterwards.
        //
        // P4-151. Two earlier attempts were rejected in review, and both
        // constraints they exposed are load-bearing here:
        //
        // 1. **The capacity comes from geometry alone.** Upstream uses bare
        //    `tj3JPEGBufSize` on the transformed specs. This port's
        //    `tj3TransformBufSize` also adds the extracted ICC length, so using
        //    it would hand `tj3Transform` a capacity larger than the buffer the
        //    caller sized with `tjTransformBufSize()` — measured at a 32x32
        //    source with a 128 KiB profile as an 8192-byte destination against
        //    a 139264-byte capacity. `transformed_specs` + `tj3JPEGBufSize` is
        //    the geometry-only path.
        //
        // 2. **Deriving the geometry must not touch the handle.** A
        //    `tj3DecompressHeader` here would overwrite compression state the
        //    caller set — subsampling, colour space, density, ICC — so an S420
        //    handle transforming an S444 source would come back reporting S444
        //    and silently compress differently afterwards. `probe` parses the
        //    source header into its own decoder and leaves the instance alone.
        let prepared: Option<(Vec<usize>, Option<Vec<TjTransform>>)> = if norealloc {
            // `tj3Transform` validates the source itself, but not before this
            // runs — and `from_raw_parts` requires a non-null pointer even for
            // a zero-length slice, so reaching it first turns a documented -1
            // into a non-unwinding abort in debug and UB in release.
            if jpeg_buf.is_null() || jpeg_size == 0 {
                // SAFETY: `with_handle` NULL-checks the handle itself.
                let _ = unsafe {
                    crate::tj3::with_handle(handle, |inst: &mut crate::tj3::TjInstance| {
                        inst.set_error("tjTransform: Invalid argument", crate::tj3::TJERR_FATAL);
                    })
                };
                return -1;
            }
            // SAFETY: non-null and non-empty per the check above; the caller's
            // contract covers validity for `jpeg_size` bytes.
            let jpeg: &[u8] = unsafe { std::slice::from_raw_parts(jpeg_buf, jpeg_size) };
            let info: libjpeg_turbo_rs::JpegInfo = match libjpeg_turbo_rs::probe(jpeg) {
                Ok(info) => info,
                Err(e) => {
                    // SAFETY: `with_handle` NULL-checks the handle itself.
                    let _ = unsafe {
                        crate::tj3::with_handle(handle, |inst: &mut crate::tj3::TjInstance| {
                            inst.set_error(format!("tjTransform: {e}"), crate::tj3::TJERR_FATAL);
                        })
                    };
                    return -1;
                }
            };
            // SAFETY: `transforms` points to `n` entries per the caller's
            // contract, checked non-NULL above with `n >= 1`.
            let caller_transforms: &[TjTransform] =
                unsafe { std::slice::from_raw_parts(transforms, n as usize) };
            let Some(sizes) = legacy_norealloc_capacities(
                info.width as c_int,
                info.height as c_int,
                info.components,
                info.subsampling.to_tjsamp(),
                caller_transforms,
            ) else {
                // Upstream's wrapper THROWs "Memory allocation failure" when
                // its own temporary array cannot be allocated; `n` is
                // caller-controlled, so aborting through Rust's infallible
                // allocation path is not an option for a C ABI.
                // SAFETY: `with_handle` NULL-checks the handle itself.
                let _ = unsafe {
                    crate::tj3::with_handle(handle, |inst: &mut crate::tj3::TjInstance| {
                        inst.set_error(
                            "tjTransform: Memory allocation failure",
                            crate::tj3::TJERR_FATAL,
                        );
                    })
                };
                return -1;
            };
            // Upstream's legacy NOREALLOC path drops *every* marker on a
            // *cold* handle, not by policy but by ordering: the wrapper
            // pre-reads the header to derive these same capacities
            // (`turbojpeg.c:3127-3149`), so when `tj3Transform` later calls
            // `jcopy_markers_setup` (`turbojpeg.c:2991-2994`) the header is
            // already parsed, the guarded re-read is skipped, and nothing was
            // registered — `jcopy_markers_execute` copies nothing, ICC
            // included. Registration is per-handle and permanent, though, so
            // on a *warm* handle — one whose earlier batch registered marker
            // processors — the pre-read saves markers and they survive.
            // Reproduced by forcing COPYNONE on a local copy of the caller's
            // transforms only while the handle is cold; never on the caller's
            // array (P4-156, #544, warm-handle state from the #548 review's
            // differential probe).
            //
            // The starved read still registers processors for *later* calls —
            // upstream's setup runs regardless — so the caller's own options
            // warm the handle here exactly as they would in `tj3Transform`.
            let markers_registered: bool = match unsafe {
                crate::tj3::with_handle(handle, |inst: &mut crate::tj3::TjInstance| {
                    let was: bool = inst.transform_markers_registered;
                    if caller_transforms
                        .iter()
                        .any(|t: &TjTransform| (t.options & crate::transform::TJXOPT_COPYNONE) == 0)
                        && inst.inner.get(libjpeg_turbo_rs::tj3::TjParam::SaveMarkers) != 0
                    {
                        inst.transform_markers_registered = true;
                    }
                    was
                })
            } {
                Some(was) => was,
                None => return -1,
            };
            let quirk: Option<Vec<TjTransform>> = if markers_registered {
                None
            } else {
                let mut copy: Vec<TjTransform> = Vec::new();
                if copy.try_reserve_exact(caller_transforms.len()).is_err() {
                    // SAFETY: `with_handle` NULL-checks the handle itself.
                    let _ = unsafe {
                        crate::tj3::with_handle(handle, |inst: &mut crate::tj3::TjInstance| {
                            inst.set_error(
                                "tjTransform: Memory allocation failure",
                                crate::tj3::TJERR_FATAL,
                            );
                        })
                    };
                    return -1;
                }
                copy.extend(caller_transforms.iter().map(|t: &TjTransform| {
                    let mut t: TjTransform = *t;
                    t.options |= crate::transform::TJXOPT_COPYNONE;
                    t
                }));
                Some(copy)
            };
            Some((sizes, quirk))
        } else {
            None
        };

        let rc: c_int = match prepared {
            Some((mut sizes, quirk)) => {
                // SAFETY: as the direct call below, with a local capacity array
                // standing in for the caller's output slots and, on a cold
                // handle, the COPYNONE-forced copy standing in for the
                // caller's transforms.
                let rc: c_int = unsafe {
                    tj3Transform(
                        handle,
                        jpeg_buf,
                        jpeg_size,
                        n,
                        dst_bufs,
                        sizes.as_mut_ptr(),
                        quirk
                            .as_ref()
                            .map_or(transforms, |q: &Vec<TjTransform>| q.as_ptr()),
                    )
                };
                // Upstream copies the produced sizes back unconditionally
                // (`turbojpeg.c:3151-3152`), so a caller reading `dstSizes`
                // after a partial failure sees what was written.
                for (index, size) in sizes.iter().enumerate() {
                    // SAFETY: `dst_sizes` has `n` entries per the contract.
                    unsafe { *dst_sizes.add(index) = *size };
                }
                rc
            }
            // SAFETY: the caller's slots carry their own capacities when the
            // flag is unset, which is the reallocating path.
            None => unsafe {
                tj3Transform(
                    handle, jpeg_buf, jpeg_size, n, dst_bufs, dst_sizes, transforms,
                )
            },
        };
        rc
    })
}

/// Geometry-only destination capacities for the legacy NOREALLOC bridge,
/// one per transform (P4-151).
///
/// Two review-rejected attempts made these constraints load-bearing:
/// `tj3JPEGBufSize` over `transformed_specs`, never the metadata-adding
/// `tj3TransformBufSize`; and a single-component source sized as
/// `TJSAMP_GRAY`, not as whatever `to_tjsamp` makes of
/// `Subsampling::Unknown` (4:4:4). The direction matters: over-stating a
/// bound you *allocate* is merely wasteful, while over-stating a capacity
/// you *trust* against the caller's `tjTransformBufSize()`-sized buffer is
/// an overrun. Since P4-156 no marker survives a cold handle's call on this
/// path, so no C-comparable payload can cross the grayscale bound to observe
/// a misderivation end-to-end — the unit tests below pin it directly
/// (P4-156 criterion 5, #544).
///
/// `None` means the array itself could not be allocated — `transforms.len()`
/// is the caller's `n`, so the allocation must be fallible rather than
/// aborting the process (#548 review).
fn legacy_norealloc_capacities(
    width: c_int,
    height: c_int,
    components: usize,
    subsamp_from_probe: c_int,
    transforms: &[TjTransform],
) -> Option<Vec<usize>> {
    /// `turbojpeg.h`: `TJSAMP_GRAY`.
    const TJSAMP_GRAY: c_int = 3;
    let src_subsamp: c_int = if components == 1 {
        TJSAMP_GRAY
    } else {
        subsamp_from_probe
    };
    let mut sizes: Vec<usize> = Vec::new();
    sizes.try_reserve_exact(transforms.len()).ok()?;
    sizes.extend(transforms.iter().map(|xform: &TjTransform| {
        let (w, h, subsamp) =
            crate::transform::transformed_specs(width, height, src_subsamp, xform);
        crate::bufsize::tj3JPEGBufSize(w, h, subsamp)
    }));
    Some(sizes)
}

// ---------------------------------------------------------------------------
// YUV (forwards to the A1-7 family in `crate::yuv`)
// ---------------------------------------------------------------------------

/// `tjEncodeYUV3(handle, srcBuf, width, pitch, height, pixelFormat,
///               dstBuf, align, subsamp, flags) -> int`.
///
/// Legacy alias matching the **upstream** `turbojpeg.h` signature:
/// the 4th argument is `pitch` (input RGB row stride in bytes — 0
/// means tight `width * bytes_per_pixel`), **not** YUV alignment.
/// The 8th argument `align` is the YUV plane row-stride alignment.
/// Sets `TJPARAM_SUBSAMP` from `subsamp`, propagates legacy
/// `flags` (`TJFLAG_BOTTOMUP`, `TJFLAG_FASTDCT`) to their
/// `TJPARAM_*` counterparts via `process_legacy_compress_flags`,
/// then forwards to `tj3EncodeYUV8` with the caller's pitch and
/// align preserved.
///
/// # Safety
///
/// C ABI entry point. `handle`, `src_buf`, `dst_buf` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tjEncodeYUV3(
    handle: *mut c_void,
    src_buf: *const u8,
    width: c_int,
    pitch: c_int,
    height: c_int,
    pixel_format: c_int,
    dst_buf: *mut u8,
    align: c_int,
    subsamp: c_int,
    flags: c_int,
) -> c_int {
    crate::unwind_guard!(-1, {
        if unsafe { tj3Set(handle, TJPARAM_SUBSAMP, subsamp) } != 0 {
            return -1;
        }
        process_legacy_compress_flags(handle, flags);
        unsafe {
            crate::yuv::tj3EncodeYUV8(
                handle,
                src_buf,
                width,
                pitch,
                height,
                pixel_format,
                dst_buf,
                // Forwarded raw, as upstream does (`turbojpeg.c:1806-1807`,
                // `:2788-2789`): the TJ3 entry validates `align` (>= 1, power
                // of two), and clamping here masked the `align < 1` half of
                // that check — a silent accept where upstream refuses
                // (#539 re-review).
                align,
            )
        }
    })
}

/// `tjDecodeYUV(handle, srcBuf, align, subsamp, dstBuf, width, pitch,
///              height, pixelFormat, flags) -> int`.
///
/// Legacy alias that forwards to `tj3DecodeYUV8` after setting
/// `TJPARAM_SUBSAMP` and propagating legacy `flags`
/// (`TJFLAG_BOTTOMUP`, `TJFLAG_FASTUPSAMPLE`, `TJFLAG_FASTDCT`) to
/// their `TJPARAM_*` counterparts on the caller's handle, mirroring
/// upstream `turbojpeg.c::processFlags(DECOMPRESS)`.
///
/// # Safety
///
/// C ABI entry point. `handle`, `src_buf`, `dst_buf` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tjDecodeYUV(
    handle: *mut c_void,
    src_buf: *const u8,
    align: c_int,
    subsamp: c_int,
    dst_buf: *mut u8,
    width: c_int,
    pitch: c_int,
    height: c_int,
    pixel_format: c_int,
    flags: c_int,
) -> c_int {
    crate::unwind_guard!(-1, {
        if unsafe { tj3Set(handle, TJPARAM_SUBSAMP, subsamp) } != 0 {
            return -1;
        }
        process_legacy_decompress_flags(handle, flags);
        unsafe {
            crate::yuv::tj3DecodeYUV8(
                handle,
                src_buf,
                // Forwarded raw, as upstream does (`turbojpeg.c:1806-1807`,
                // `:2788-2789`): the TJ3 entry validates `align` (>= 1, power
                // of two), and clamping here masked the `align < 1` half of
                // that check — a silent accept where upstream refuses
                // (#539 re-review).
                align,
                dst_buf,
                width,
                pitch,
                height,
                pixel_format,
            )
        }
    })
}

// Legacy `flags` bits per upstream `turbojpeg.h`. We translate the
// subset that round-trips through `TJPARAM_*`; unknown bits are
// silently ignored (matching upstream's behaviour for the
// remaining `TJFLAG_FORCE*` SIMD-dispatch hints).
const TJFLAG_FASTUPSAMPLE: c_int = 256;
const TJFLAG_FASTDCT: c_int = 2048;
const TJFLAG_ACCURATEDCT: c_int = 4096;
const TJFLAG_STOPONWARNING: c_int = 8192;
const TJFLAG_PROGRESSIVE: c_int = 16384;
const TJFLAG_LIMITSCANS: c_int = 32768;
// `TJFLAG_BOTTOMUP` is also defined module-locally near the
// load/save wrappers; keep that single canonical declaration.
const TJPARAM_PROGRESSIVE: c_int = 12;
const TJPARAM_FASTUPSAMPLE: c_int = 9;
const TJPARAM_FASTDCT: c_int = 10;
const TJPARAM_STOPONWARNING: c_int = 0;
const TJPARAM_SCANLIMIT: c_int = 13;

/// Mirror of upstream `turbojpeg.c::processFlags(handle, flags,
/// COMPRESS)`. Sets the `TJPARAM_*` counterparts of legacy
/// compress-side flag bits on the caller's handle.
///
/// **FastDCT semantics**: upstream does NOT use `TJFLAG_FASTDCT`
/// directly on COMPRESS. It computes
/// `fastDCT = (quality < 96) && !(flags & TJFLAG_ACCURATEDCT)`.
/// We read the current quality back via
/// `tj3Get(handle, TJPARAM_QUALITY)` and apply the same rule. Since P4-155
/// a fresh handle reads back -1 (unset) here, and `-1 < 96` selects
/// `TJPARAM_FASTDCT=1` exactly as upstream's `processFlags` does on its own
/// unset default (`turbojpeg.c:554-558`); quality ≥ 96 or
/// `TJFLAG_ACCURATEDCT` clears it.
fn process_legacy_compress_flags(handle: *mut c_void, flags: c_int) {
    let _ = unsafe {
        tj3Set(
            handle,
            TJPARAM_BOTTOMUP,
            (flags & TJFLAG_BOTTOMUP != 0) as c_int,
        )
    };
    let _ = unsafe {
        tj3Set(
            handle,
            TJPARAM_PROGRESSIVE,
            (flags & TJFLAG_PROGRESSIVE != 0) as c_int,
        )
    };
    let quality: c_int = unsafe { crate::tj3::tj3Get(handle, TJPARAM_QUALITY) };
    let accurate_dct: bool = (flags & TJFLAG_ACCURATEDCT) != 0;
    let fast_dct: bool = quality < 96 && !accurate_dct;
    let _ = unsafe { tj3Set(handle, TJPARAM_FASTDCT, fast_dct as c_int) };
}

/// Mirror of upstream `turbojpeg.c::processFlags(handle, flags,
/// DECOMPRESS)` (`:539-570`). On the decompress side, `fastDCT` is driven
/// directly by `TJFLAG_FASTDCT` (no quality/ACCURATEDCT interplay
/// applies — there is no compression quality knob to balance
/// against).
fn process_legacy_decompress_flags(handle: *mut c_void, flags: c_int) {
    // Each flag sets its parameter or clears it: a legacy call has no other
    // way to say "off".
    for (param, flag) in [
        (TJPARAM_BOTTOMUP, TJFLAG_BOTTOMUP),
        (TJPARAM_FASTUPSAMPLE, TJFLAG_FASTUPSAMPLE),
        (TJPARAM_NOREALLOC, TJFLAG_NOREALLOC),
        (TJPARAM_FASTDCT, TJFLAG_FASTDCT),
        (TJPARAM_STOPONWARNING, TJFLAG_STOPONWARNING),
        (TJPARAM_PROGRESSIVE, TJFLAG_PROGRESSIVE),
    ] {
        // SAFETY: the caller's handle, on which `tj3Set` is a legal call.
        let _ = unsafe { tj3Set(handle, param, (flags & flag != 0) as c_int) };
    }
    // The limit is only ever set, so one from `tj3Set` stays (`:568`).
    if flags & TJFLAG_LIMITSCANS != 0 {
        // SAFETY: as above.
        let _ = unsafe { tj3Set(handle, TJPARAM_SCANLIMIT, 500) };
    }
}

// ---------------------------------------------------------------------------
// Buffer sizing (pure computations — no handle required)
// ---------------------------------------------------------------------------

/// `tjBufSize(width, height, jpegSubsamp) -> unsigned long`.
///
/// Mirrors the C wrapper semantics in `turbojpeg.c`: internally delegates
/// to `tj3JPEGBufSize` and returns `(unsigned long)-1` (usize::MAX) when
/// the TJ3 helper returns 0 (invalid input or overflow), so callers that
/// compare against `(unsigned long)-1` — as `tjunittest.c::overflowTest`
/// does — see a stable "error" sentinel.
#[no_mangle]
pub extern "C" fn tjBufSize(width: c_int, height: c_int, jpeg_subsamp: c_int) -> usize {
    crate::unwind_guard!(usize::MAX, {
        let retval: usize = crate::bufsize::tj3JPEGBufSize(width, height, jpeg_subsamp);
        if retval == 0 {
            usize::MAX
        } else {
            retval
        }
    })
}

/// `TJBUFSIZE(width, height) -> unsigned long` — TurboJPEG 1.0 legacy
/// upper-bound sizing helper that assumes 4:4:4 and the widest worst
/// case. Returns `(unsigned long)-1` (usize::MAX) on invalid input, per
/// the historical contract in `turbojpeg.c`.
#[no_mangle]
pub extern "C" fn TJBUFSIZE(width: c_int, height: c_int) -> usize {
    crate::unwind_guard!(usize::MAX, {
        if width < 1 || height < 1 {
            return usize::MAX;
        }
        // Matches turbojpeg.c: PAD(width, 16) * PAD(height, 16) * 6 + 2048.
        let pad_w: usize = ((width as usize) + 15) & !15;
        let pad_h: usize = ((height as usize) + 15) & !15;
        pad_w
            .checked_mul(pad_h)
            .and_then(|v| v.checked_mul(6))
            .and_then(|v| v.checked_add(2048))
            .unwrap_or(usize::MAX)
    })
}

/// `TJBUFSIZEYUV(width, height, subsamp) -> unsigned long` — TurboJPEG
/// 1.1 legacy helper that delegates to `tjBufSizeYUV`.
#[no_mangle]
pub extern "C" fn TJBUFSIZEYUV(width: c_int, height: c_int, subsamp: c_int) -> usize {
    crate::unwind_guard!(usize::MAX, { tjBufSizeYUV(width, height, subsamp) })
}

/// `tjBufSizeYUV(width, height, subsamp) -> unsigned long` — TurboJPEG
/// 1.1 legacy wrapper that hard-codes `align = 4`.
#[no_mangle]
pub extern "C" fn tjBufSizeYUV(width: c_int, height: c_int, subsamp: c_int) -> usize {
    crate::unwind_guard!(usize::MAX, { tjBufSizeYUV2(width, 4, height, subsamp) })
}

/// `tjBufSizeYUV2(width, align, height, subsamp) -> unsigned long`.
///
/// Delegates to `tj3YUVBufSize` and returns `(unsigned long)-1`
/// (usize::MAX) on the 0-return error path, matching the C wrapper in
/// `turbojpeg.c`. `tjunittest.c::overflowTest` relies on this sentinel
/// when `align` is a non-power-of-two or negative value.
#[no_mangle]
pub extern "C" fn tjBufSizeYUV2(
    width: c_int,
    align: c_int,
    height: c_int,
    subsamp: c_int,
) -> usize {
    crate::unwind_guard!(usize::MAX, {
        let retval: usize = crate::bufsize::tj3YUVBufSize(width, align, height, subsamp);
        if retval == 0 {
            usize::MAX
        } else {
            retval
        }
    })
}

/// `tjPlaneSizeYUV(componentID, width, stride, height, subsamp)`.
///
/// Delegates to `tj3YUVPlaneSize` and returns `(unsigned long)-1` on the
/// 0-return error path, matching the C wrapper's sentinel value.
#[no_mangle]
pub extern "C" fn tjPlaneSizeYUV(
    component_id: c_int,
    width: c_int,
    stride: c_int,
    height: c_int,
    subsamp: c_int,
) -> usize {
    crate::unwind_guard!(usize::MAX, {
        let retval: usize =
            crate::bufsize::tj3YUVPlaneSize(component_id, width, stride, height, subsamp);
        if retval == 0 {
            usize::MAX
        } else {
            retval
        }
    })
}

/// `tjPlaneWidth(componentID, width, subsamp)`.
///
/// Delegates to `tj3YUVPlaneWidth` and maps its 0 to the pre-3.0 `-1`
/// sentinel, exactly as upstream does (`turbojpeg.c`):
///
/// ```c
/// int retval = tj3YUVPlaneWidth(componentID, width, subsamp);
/// return (retval == 0) ? -1 : retval;
/// ```
///
/// Delegating is what makes the `componentID >= nc` bound apply here. The
/// previous implementation re-derived the answer from the root-crate
/// `yuv_plane_width`, whose `Subsampling` argument has no grayscale variant, so
/// this layer had to translate `TJSAMP_GRAY` into `S444` and the distinction was
/// gone by the time the helper saw it: grayscale components 1 and 2 came back as
/// full-size planes instead of being rejected (P4-126). Same shape as P4-125 —
/// upstream needs one guard because it delegates; re-deriving needs a second
/// copy of every bound.
#[no_mangle]
pub extern "C" fn tjPlaneWidth(component_id: c_int, width: c_int, subsamp: c_int) -> c_int {
    crate::unwind_guard!(-1, {
        match crate::bufsize::tj3YUVPlaneWidth(component_id, width, subsamp) {
            0 => -1,
            retval => retval,
        }
    })
}

/// `tjPlaneHeight(componentID, height, subsamp)`.
///
/// Delegates to `tj3YUVPlaneHeight` for the reasons given on
/// [`tjPlaneWidth`].
#[no_mangle]
pub extern "C" fn tjPlaneHeight(component_id: c_int, height: c_int, subsamp: c_int) -> c_int {
    crate::unwind_guard!(-1, {
        match crate::bufsize::tj3YUVPlaneHeight(component_id, height, subsamp) {
            0 => -1,
            retval => retval,
        }
    })
}

// ---------------------------------------------------------------------------
// Load / Save — handle-less legacy ABI delegating to tj3LoadImage8 / tj3SaveImage8
// ---------------------------------------------------------------------------

/// Snapshot the temporary handle's last-error message into the calling
/// thread's no-handle error string, so that `tj3GetErrorStr(NULL)` /
/// `tjGetErrorStr2(NULL)` on the same thread return a meaningful
/// diagnostic after the temp handle is destroyed. Upstream
/// `turbojpeg.c::tjLoadImage` / `tjSaveImage` surface the inner error the
/// same way: every `THROW` in `tj3LoadImage8` / `tj3SaveImage8` also
/// writes the thread-local `errStr` (`turbojpeg.c:254-291`).
fn copy_handle_error_to_no_handle_slot(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    // SAFETY: handle is non-NULL and was returned by tj3Init above.
    let inst: &crate::tj3::TjInstance = unsafe { &*(handle as *const crate::tj3::TjInstance) };
    if let Ok(s) = inst.current_error().to_str() {
        crate::bufsize::set_no_handle_error(s);
    }
}

/// `tjLoadImage(filename, width, align, height, pixelFormat, flags)`.
///
/// Legacy 2.x signature is **handle-less** — upstream `turbojpeg.c`
/// allocates a temporary `tjhandle`, sets `TJPARAM_BOTTOMUP` from
/// `flags & TJFLAG_BOTTOMUP`, calls `tj3LoadImage8`, then frees the
/// handle. We mirror that exactly, including snapshotting the
/// temp handle's last-error into the calling thread's no-handle error
/// string before destroying so callers can recover the diagnostic via
/// `tjGetErrorStr2(NULL)`.
///
/// # Safety
///
/// C ABI entry point. `filename`, `width`, `height`, `pixel_format` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tjLoadImage(
    filename: *const c_char,
    width: *mut c_int,
    align: c_int,
    height: *mut c_int,
    pixel_format: *mut c_int,
    flags: c_int,
) -> *mut u8 {
    crate::unwind_guard!(std::ptr::null_mut(), {
        // Create a temporary decompress handle so the underlying TJ3
        // form has somewhere to record errors. `TJINIT_DECOMPRESS = 2`
        // matches `tj3.rs` and `turbojpeg.h`.
        let h: *mut c_void = crate::tj3::tj3Init(2);
        if h.is_null() {
            crate::bufsize::set_no_handle_error("tjLoadImage: tj3Init(TJINIT_DECOMPRESS) failed");
            return std::ptr::null_mut();
        }
        if (flags & TJFLAG_BOTTOMUP) != 0 {
            // TJPARAM_BOTTOMUP = 0 in turbojpeg.h, but use the
            // tj3-published constant via tj3Set to stay layout-independent.
            let _ = unsafe { crate::tj3::tj3Set(h, TJPARAM_BOTTOMUP, 1) };
        }
        let buf: *mut u8 = unsafe {
            crate::imageio::tj3LoadImage8(h, filename, width, align, height, pixel_format)
        };
        if buf.is_null() {
            copy_handle_error_to_no_handle_slot(h);
        }
        // SAFETY: `h` came from tj3Init above, is non-null, has not been
        // destroyed, and no other thread can name it — it never left this
        // function.
        unsafe { crate::tj3::tj3Destroy(h) };
        buf
    })
}

/// `tjSaveImage(filename, buffer, width, pitch, height, pixelFormat, flags)`.
///
/// Legacy 2.x signature: also handle-less. Same handle lifecycle as
/// `tjLoadImage` (temp `tjhandle`, propagate `TJFLAG_BOTTOMUP`,
/// delegate, free, copy error before destroy).
///
/// # Safety
///
/// C ABI entry point. `filename`, `buffer` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tjSaveImage(
    filename: *const c_char,
    buffer: *const u8,
    width: c_int,
    pitch: c_int,
    height: c_int,
    pixel_format: c_int,
    flags: c_int,
) -> c_int {
    crate::unwind_guard!(-1, {
        let h: *mut c_void = crate::tj3::tj3Init(1); // TJINIT_COMPRESS
        if h.is_null() {
            crate::bufsize::set_no_handle_error("tjSaveImage: tj3Init(TJINIT_COMPRESS) failed");
            return -1;
        }
        if (flags & TJFLAG_BOTTOMUP) != 0 {
            let _ = unsafe { crate::tj3::tj3Set(h, TJPARAM_BOTTOMUP, 1) };
        }
        let rc: c_int = unsafe {
            crate::imageio::tj3SaveImage8(h, filename, buffer, width, pitch, height, pixel_format)
        };
        if rc != 0 {
            copy_handle_error_to_no_handle_slot(h);
        }
        // SAFETY: `h` came from tj3Init above, is non-null, has not been
        // destroyed, and no other thread can name it — it never left this
        // function.
        unsafe { crate::tj3::tj3Destroy(h) };
        rc
    })
}

/// Legacy `TJFLAG_BOTTOMUP` bit and `TJPARAM_BOTTOMUP` index per
/// upstream `turbojpeg.h`. Kept module-local so legacy translation
/// doesn't pull in additional constant exports.
const TJFLAG_BOTTOMUP: c_int = 2;
const TJPARAM_BOTTOMUP: c_int = 1;

// ---------------------------------------------------------------------------
// Error reporting
// ---------------------------------------------------------------------------

/// `tjGetErrorStr2(handle) -> const char *` — identical to
/// `tj3GetErrorStr` with a handle-aware NULL fallback.
///
/// # Safety
///
/// C ABI entry point. `handle` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tjGetErrorStr2(handle: *mut c_void) -> *const c_char {
    crate::unwind_guard!(std::ptr::null(), { unsafe { tj3GetErrorStr(handle) } })
}

// ---------------------------------------------------------------------------
// Width-from-scaled-dimensions helper referenced by some legacy users.
// Exported for binary compat but powered by the Rust `calc_jpeg_dimensions`.
// ---------------------------------------------------------------------------

#[allow(dead_code)]
fn _calc_reference(w: i32, h: i32) {
    // Kept as a compile-time reference to the sizing helper we depend on.
    let (_w, _h) = calc_jpeg_dimensions(w as usize, h as usize, Subsampling::S420);
}

// Silence a potentially-unused constant on targets where TjRegion is not
// referenced by this module directly (the file imports it for legacy
// consumers that include this header).
#[allow(dead_code)]
const _TJREGION_MARKER: TjRegion = TjRegion {
    x: 0,
    y: 0,
    w: 0,
    h: 0,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// `turbojpeg.h`: `TJSAMP_444` / `TJSAMP_420` / `TJSAMP_GRAY`.
    const TJSAMP_444: c_int = 0;
    const TJSAMP_420: c_int = 2;
    const TJSAMP_GRAY: c_int = 3;

    fn identity() -> TjTransform {
        // SAFETY: `#[repr(C)]` plain data; all-zero is the identity transform.
        unsafe { std::mem::zeroed() }
    }

    /// P4-156 criterion 5 (#544): a single-component source is sized as
    /// `TJSAMP_GRAY`. `probe` reports `Subsampling::Unknown` for grayscale
    /// (no chroma planes to describe), and `to_tjsamp` maps that to 4:4:4 —
    /// a capacity larger than the caller's `tjBufSize(w, h, TJSAMP_GRAY)`
    /// buffer, which `tj3Transform` would then trust. The end-to-end
    /// observation of that overrun needed an ICC-inflated payload, which the
    /// P4-156 marker parity removed; this pins the derivation itself.
    #[test]
    fn single_component_source_is_sized_as_gray() {
        let caps: Vec<usize> =
            legacy_norealloc_capacities(32, 32, 1, TJSAMP_444, &[identity()]).expect("capacities");
        assert_eq!(
            caps,
            vec![crate::bufsize::tj3JPEGBufSize(32, 32, TJSAMP_GRAY)]
        );
        assert!(
            caps[0] < crate::bufsize::tj3JPEGBufSize(32, 32, TJSAMP_444),
            "the 4:4:4 bound would over-state a capacity the bridge trusts \
             against the caller's gray-sized buffer"
        );
    }

    /// Multi-component sources keep the probe's subsampling — the gray
    /// override must not leak past `components == 1`.
    #[test]
    fn three_component_source_keeps_the_probed_subsampling() {
        let caps: Vec<usize> =
            legacy_norealloc_capacities(64, 48, 3, TJSAMP_420, &[identity()]).expect("capacities");
        assert_eq!(
            caps,
            vec![crate::bufsize::tj3JPEGBufSize(64, 48, TJSAMP_420)]
        );
    }

    /// One capacity per transform, each from its own transformed geometry —
    /// a 90° rotation of a non-square image swaps the dimensions.
    #[test]
    fn each_transform_gets_its_own_transformed_geometry() {
        /// `turbojpeg.h`: `TJXOP_ROT90`.
        const TJXOP_ROT90: c_int = 5;
        let mut rot: TjTransform = identity();
        rot.op = TJXOP_ROT90;
        let caps: Vec<usize> =
            legacy_norealloc_capacities(64, 48, 3, TJSAMP_444, &[identity(), rot])
                .expect("capacities");
        assert_eq!(
            caps,
            vec![
                crate::bufsize::tj3JPEGBufSize(64, 48, TJSAMP_444),
                crate::bufsize::tj3JPEGBufSize(48, 64, TJSAMP_444),
            ]
        );
    }
}

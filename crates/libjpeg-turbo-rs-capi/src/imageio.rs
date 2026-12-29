//! TJ3 `LoadImage*` / `SaveImage*` shims.
//!
//! `tj3LoadImage8` / `tj3SaveImage8` route through the Rust BMP/PPM
//! helpers in `libjpeg_turbo_rs::api::image_io`. Returned buffers are
//! libc-allocated so callers can release them with `tj3Free` or
//! `free()` (matching upstream's contract).
//!
//! 12-bit and 16-bit forms remain stubs because the underlying Rust
//! image I/O is currently 8-bit-only. They record an error and
//! return NULL / `-1` so callers see a clear "not supported yet"
//! message rather than silent corruption.

use std::ffi::{c_char, c_int, c_void, CStr};

use libjpeg_turbo_rs::common::layout::{checked_span, ImageLayout};
use libjpeg_turbo_rs::PixelFormat;

use crate::alloc::{libc_free, libc_from_slice};
use crate::convert::{pixel_format_from_tj, pixel_format_to_tj, TJPF_BGR, TJPF_RGB};
use crate::tj3::{with_handle, TJERR_FATAL};

/// In-place R↔B swap on RGB or BGR row data. `bytes` must be a
/// 3-byte-per-pixel buffer; trailing bytes (e.g. partial last
/// pixel) are ignored. Used to flip between TJPF_RGB and TJPF_BGR.
fn rb_swap_3bpp(bytes: &mut [u8]) {
    for px in bytes.chunks_exact_mut(3) {
        px.swap(0, 2);
    }
}

/// Reverse the row order of a buffer in-place. `row_bytes` is the
/// stride in bytes; the trailing bytes (if `bytes.len() % row_bytes
/// != 0`) are left alone. Used to honour `TJPARAM_BOTTOMUP`.
fn flip_rows_in_place(bytes: &mut [u8], row_bytes: usize) {
    if row_bytes == 0 {
        return;
    }
    let rows: usize = bytes.len() / row_bytes;
    let mut top: usize = 0;
    let mut bot: usize = rows.saturating_sub(1);
    while top < bot {
        let (lo, hi) = bytes.split_at_mut(bot * row_bytes);
        lo[top * row_bytes..top * row_bytes + row_bytes].swap_with_slice(&mut hi[..row_bytes]);
        top += 1;
        bot -= 1;
    }
}

/// Strip alpha / padding bytes from a 4-bpp packed-pixel buffer to
/// produce dense 3-bpp RGB or BGR. `pf` chooses which 3 channels to
/// keep:
/// - `TJPF_RGBX` / `TJPF_RGBA` → keep bytes 0..3 (R, G, B), drop 3
/// - `TJPF_BGRX` / `TJPF_BGRA` → same as above, but pixels are BGR
/// - `TJPF_XRGB` / `TJPF_ARGB` → keep bytes 1..4 (skip alpha at 0)
/// - `TJPF_XBGR` / `TJPF_ABGR` → keep bytes 1..4 (skip alpha at 0,
///   pixels are BGR)
///
/// Returns the dense buffer plus its 3-bpp format (TJPF_RGB or
/// TJPF_BGR).
fn strip_alpha_to_3bpp(src: &[u8], width: usize, height: usize, src_tj: c_int) -> (Vec<u8>, c_int) {
    let bytes: usize = width * height * 3;
    let mut dst: Vec<u8> = Vec::with_capacity(bytes);
    let (b0, b1, b2, dst_tj): (usize, usize, usize, c_int) = match src_tj {
        crate::convert::TJPF_RGBX | crate::convert::TJPF_RGBA => (0, 1, 2, TJPF_RGB),
        crate::convert::TJPF_BGRX | crate::convert::TJPF_BGRA => (0, 1, 2, TJPF_BGR),
        crate::convert::TJPF_XRGB | crate::convert::TJPF_ARGB => (1, 2, 3, TJPF_RGB),
        crate::convert::TJPF_XBGR | crate::convert::TJPF_ABGR => (1, 2, 3, TJPF_BGR),
        _ => (0, 1, 2, src_tj),
    };
    for px in src.chunks_exact(4) {
        dst.push(px[b0]);
        dst.push(px[b1]);
        dst.push(px[b2]);
    }
    (dst, dst_tj)
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

unsafe fn cstr_to_path(filename: *const c_char) -> Option<&'static str> {
    if filename.is_null() {
        return None;
    }
    // SAFETY: caller guarantees a NUL-terminated C string. The lifetime
    // is bounded by the caller's storage; we cast to `'static` only to
    // satisfy the borrow checker on the immediate downstream use, which
    // copies the bytes into an owned `Path` before this function
    // returns.
    let cs: &CStr = unsafe { CStr::from_ptr(filename) };
    cs.to_str().ok()
}

/// Round `v` up to a multiple of `align`, which its sole caller has already
/// validated as a **positive** power of two.
///
/// The multiply cannot wrap under that contract: the result is at most
/// `v + align - 1`; `v` is a row length bounded by `isize::MAX` (a
/// `checked_span` proved it); and positivity caps `align` at 2^30, since 2^31
/// is negative as a `c_int`. Worst case on ILP32 is `(2^31 - 1) + (2^30 - 1)`,
/// still inside `usize`. Both halves of that argument are the caller's to
/// keep, so the debug assertion states the one this function can see.
fn align_to(v: usize, align: usize) -> usize {
    debug_assert!(
        align.is_power_of_two(),
        "align_to: caller must validate align ({align}) as a positive power of two"
    );
    if align <= 1 {
        v
    } else {
        v.div_ceil(align) * align
    }
}

// ---------------------------------------------------------------------------
// tj3LoadImage8 / 12 / 16
// ---------------------------------------------------------------------------

/// `tj3LoadImage8(handle, filename, width, align, height, pixelFormat)`.
///
/// Reads a BMP or PPM/PGM file into a freshly libc-allocated buffer.
/// On success: returns the buffer, writes width/height/pixelFormat
/// outputs, and the caller releases the buffer via `tj3Free`. On
/// failure: returns NULL, leaving outputs unchanged, with a
/// descriptive error string installed on the handle.
///
/// Pixel-format negotiation:
///
/// * If `*pixel_format == TJPF_UNKNOWN (-1)` (or unset), we use the
///   file's native format and write that back through the
///   `*pixel_format` out-param.
/// * If `*pixel_format` names a specific TJPF code AND it matches the
///   file's native format, we use it directly.
/// * If the requested format differs from the file's native format,
///   we currently return an error — pixel-format conversion is
///   tracked as follow-up work; stock libjpeg-turbo accepts any
///   TJPF the upstream BMP/PPM reader can produce, but only a subset
///   matches Rust's `PixelFormat` losslessly.
///
/// `align` is the minimum row stride alignment in bytes; we honour
/// it by padding each row out to a multiple of `align`. It must be a
/// positive power of two, as upstream requires
/// (`turbojpeg-mp.c:321-325`); `align == 1` means dense (no padding),
/// and `0`, a negative or a non-power-of-two is an error.
///
/// # Safety
///
/// C ABI entry point. `handle`, `filename`, `width`, `height`, `pixel_format` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3LoadImage8(
    handle: *mut c_void,
    filename: *const c_char,
    width: *mut c_int,
    align: c_int,
    height: *mut c_int,
    pixel_format: *mut c_int,
) -> *mut u8 {
    crate::unwind_guard!(std::ptr::null_mut(), {
        // Defined outside the `unsafe` block below so the body's own `unsafe`
        // blocks stay meaningful rather than nesting inside a blanket one.
        let body = |inst: &mut crate::tj3::TjInstance| -> *mut u8 {
            let path: &str = match unsafe { cstr_to_path(filename) } {
                Some(p) => p,
                None => {
                    inst.set_error("tj3LoadImage8: filename is NULL or not UTF-8", TJERR_FATAL);
                    return std::ptr::null_mut();
                }
            };
            let bytes: Vec<u8> = match std::fs::read(path) {
                Ok(b) => b,
                Err(e) => {
                    inst.set_error(
                        format!("tj3LoadImage8: cannot read {path}: {e}"),
                        TJERR_FATAL,
                    );
                    return std::ptr::null_mut();
                }
            };
            // `align` is a row-stride quantum, so only a positive power of two
            // describes one. Upstream refuses anything else — `align < 1` with
            // "Invalid argument" and a non-power-of-two with "Alignment must be
            // a power of 2" (`turbojpeg-mp.c:321-325`) — while this port used
            // to run `align.max(1)`, silently rounding 0 and negatives up to
            // "dense" and computing `div_ceil(3) * 3` for a nonsense quantum
            // like 3. Both then reported success on a buffer whose stride the
            // caller could not have predicted (P4-139).
            //
            // Placed after the read so a missing file still wins, as it does
            // upstream: `tj3LoadImage8` opens the file before the helper that
            // validates `align` (`turbojpeg-mp.c:463-468`).
            if align < 1 {
                inst.set_error(
                    format!("tj3LoadImage8: align must be >= 1 (got {align})"),
                    TJERR_FATAL,
                );
                return std::ptr::null_mut();
            }
            if (align as u32).count_ones() != 1 {
                inst.set_error(
                    format!("tj3LoadImage8: align must be a power of 2 (got {align})"),
                    TJERR_FATAL,
                );
                return std::ptr::null_mut();
            }

            // Probe the first 8 bytes for the PNG signature before dispatching.
            // When PNG is detected but the `png` feature is not compiled in, return
            // a clear diagnostic so the caller knows what to do.
            let is_png: bool = bytes.len() >= 8
                && bytes[..8] == [0x89u8, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
            if is_png {
                #[cfg(not(feature = "png"))]
                {
                    inst.set_error(
                    "tj3LoadImage8: PNG support not enabled in this build (rebuild with --features png)",
                    TJERR_FATAL,
                );
                    return std::ptr::null_mut();
                }
            }
            // Detect BMP magic before delegating to the parser; upstream
            // TurboJPEG returns BMP pixels in TJPF_BGR even though the
            // Rust loader normalises 24-bit BMP to PixelFormat::Rgb. We
            // swap R↔B post-load so the visible default matches stock.
            let is_bmp: bool = bytes.len() >= 2 && bytes[0] == b'B' && bytes[1] == b'M';
            let mut img: libjpeg_turbo_rs::LoadedImage =
                match libjpeg_turbo_rs::load_image_from_bytes(&bytes) {
                    Ok(i) => i,
                    Err(e) => {
                        inst.set_error(
                            format!("tj3LoadImage8: parse failed for {path}: {e}"),
                            TJERR_FATAL,
                        );
                        return std::ptr::null_mut();
                    }
                };
            // The caller learns the size through two `int`s and finds the rows
            // with them, so an image they cannot describe is refused. Upstream
            // never gets here: it stops at 65500 (`rdbmp.c:520`,
            // `rdppm.c:733`, `rdpng.c:495`).
            let (Ok(out_width), Ok(out_height)) =
                (c_int::try_from(img.width), c_int::try_from(img.height))
            else {
                inst.set_error(
                    "tj3LoadImage8: image dimensions exceed the range of int",
                    TJERR_FATAL,
                );
                return std::ptr::null_mut();
            };
            let mut native_tj: c_int = pixel_format_to_tj(img.pixel_format);
            if native_tj < 0 {
                inst.set_error(
                    "tj3LoadImage8: file pixel format has no TJPF mapping",
                    TJERR_FATAL,
                );
                return std::ptr::null_mut();
            }
            // Convert RGB→BGR for BMP sources so upstream TurboJPEG
            // semantics hold. PPM/PGM stay in their native format.
            if is_bmp && native_tj == TJPF_RGB {
                rb_swap_3bpp(&mut img.pixels);
                native_tj = TJPF_BGR;
            }

            // Honour caller-requested pixel format when possible. A negative
            // value means "use file's native format". Today we support the
            // identity match plus the RGB↔BGR swap (both directions) for
            // 3-bpp source data; other conversions return an error.
            let mut effective_tj: c_int = native_tj;
            if !pixel_format.is_null() {
                let req: c_int = unsafe { *pixel_format };
                if req >= 0 && req != native_tj {
                    if (native_tj == TJPF_RGB && req == TJPF_BGR)
                        || (native_tj == TJPF_BGR && req == TJPF_RGB)
                    {
                        rb_swap_3bpp(&mut img.pixels);
                        effective_tj = req;
                    } else {
                        inst.set_error(
                        format!(
                            "tj3LoadImage8: pixel-format conversion not yet supported (file is TJPF={native_tj}, requested TJPF={req})"
                        ),
                        TJERR_FATAL,
                    );
                        return std::ptr::null_mut();
                    }
                }
            }
            let native_tj: c_int = effective_tj;

            // Every factor below comes from the decoded file rather than a
            // constant, so the products are checked: `row_dense * height`
            // sized a `libc_malloc` with nothing between it and a wrap
            // (P4-139). The row length is separated from the total because
            // they fail for different reasons and on 32-bit the row is the
            // arm that fires first — collapsing them would cost the caller
            // the diagnostic that says which factor was at fault.
            let bpp: usize = img.pixel_format.bytes_per_pixel();
            let row_dense: usize = match checked_span(&[img.width, bpp], "tj3LoadImage8 image row")
            {
                Ok(bytes) => bytes,
                Err(_) => {
                    inst.set_error(
                        "tj3LoadImage8: width * bytes_per_pixel overflows",
                        TJERR_FATAL,
                    );
                    return std::ptr::null_mut();
                }
            };
            let dense: ImageLayout =
                match ImageLayout::packed(img.width, img.height, bpp, "tj3LoadImage8 image") {
                    Ok(layout) => layout,
                    Err(_) => {
                        inst.set_error(
                            "tj3LoadImage8: image dimensions overflow the buffer size",
                            TJERR_FATAL,
                        );
                        return std::ptr::null_mut();
                    }
                };

            // Bottom-up row order: stock TurboJPEG returns rows top-to-bottom
            // by default. When the caller set TJPARAM_BOTTOMUP / TJFLAG_BOTTOMUP,
            // flip the row order in-place before we copy out. Use the live
            // `inst` borrow rather than re-dereferencing `handle` to avoid
            // aliasing two `&mut TjInstance` to the same allocation.
            //
            // Runs after the guard above, not before: the flip needs the same
            // row length, and computing it a second time as a plain product
            // put an unchecked multiply ahead of the check that was supposed
            // to cover it.
            if inst.bottom_up_flag() {
                flip_rows_in_place(&mut img.pixels, row_dense);
            }

            // Pad rows out to `align` bytes if requested.
            let row_stride: usize = align_to(row_dense, align as usize);
            // Deliberately `row_stride * height` and not the layout's strided
            // total: the returned buffer's documented length is `pitch *
            // height` (`turbojpeg-mp.c:404-412` mallocs exactly that), padding
            // past the final row included, and callers size their reads by the
            // same formula. Only the arithmetic is borrowed here, not the
            // last-row rule.
            let total: usize = match checked_span(
                &[row_stride, img.height],
                "tj3LoadImage8 aligned output buffer",
            ) {
                Ok(bytes) => bytes,
                Err(_) => {
                    inst.set_error(
                        "tj3LoadImage8: aligned row stride overflows the buffer size",
                        TJERR_FATAL,
                    );
                    return std::ptr::null_mut();
                }
            };
            // The loader's contract, made self-checking now that the expected
            // length is in hand: the row loop below reads `height` rows of
            // `row_dense` from `img.pixels`, so a short buffer would be an
            // out-of-bounds read rather than a wrong picture.
            debug_assert_eq!(
                img.pixels.len(),
                dense.packed_bytes(),
                "load_image_from_bytes returned {} bytes for a {}x{} image at {bpp} bpp",
                img.pixels.len(),
                img.width,
                img.height
            );
            let buf_ptr: *mut u8 = if row_stride == row_dense {
                // No padding — copy the dense buffer directly.
                libc_from_slice(&img.pixels)
            } else {
                let p: *mut u8 = crate::alloc::libc_malloc(total);
                if !p.is_null() {
                    for y in 0..img.height {
                        let src_off: usize = dense.row_offset(y);
                        let dst_off: usize = y * row_stride;
                        // SAFETY: `p` owns `total` bytes; `row_dense ≤ row_stride`
                        // ensures the copy stays inside the destination row.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                img.pixels.as_ptr().add(src_off),
                                p.add(dst_off),
                                row_dense,
                            );
                        }
                    }
                }
                p
            };
            if buf_ptr.is_null() {
                inst.set_error("tj3LoadImage8: out of memory", TJERR_FATAL);
                return std::ptr::null_mut();
            }

            if !width.is_null() {
                unsafe { *width = out_width };
            }
            if !height.is_null() {
                unsafe { *height = out_height };
            }
            if !pixel_format.is_null() {
                unsafe { *pixel_format = native_tj };
            }
            buf_ptr
        };

        // SAFETY: `with_handle` NULL-checks; the caller owns handle validity
        // and exclusivity per its contract.
        unsafe { with_handle(handle, body) }.unwrap_or(std::ptr::null_mut())
    })
}

/// `tj3LoadImage12(handle, filename, width, align, height, pixelFormat) -> short *`.
///
/// # Safety
///
/// C ABI entry point. `handle`, `_filename`, `_width`, `_height`, `_pixel_format` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3LoadImage12(
    handle: *mut c_void,
    _filename: *const c_char,
    _width: *mut c_int,
    _align: c_int,
    _height: *mut c_int,
    _pixel_format: *mut c_int,
) -> *mut i16 {
    crate::unwind_guard!(std::ptr::null_mut(), {
        // SAFETY: `with_handle` NULL-checks; the caller owns handle validity
        // and exclusivity per its contract.
        let body = |inst: &mut crate::tj3::TjInstance| {
            inst.set_error(
                "tj3LoadImage12: 12-bit image load not routed through the Rust shim yet",
                TJERR_FATAL,
            );
        };
        unsafe { with_handle(handle, body) };
        std::ptr::null_mut()
    })
}

/// `tj3LoadImage16(handle, filename, width, align, height, pixelFormat) -> unsigned short *`.
///
/// # Safety
///
/// C ABI entry point. `handle`, `_filename`, `_width`, `_height`, `_pixel_format` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3LoadImage16(
    handle: *mut c_void,
    _filename: *const c_char,
    _width: *mut c_int,
    _align: c_int,
    _height: *mut c_int,
    _pixel_format: *mut c_int,
) -> *mut u16 {
    crate::unwind_guard!(std::ptr::null_mut(), {
        // SAFETY: as `tj3LoadImage12` above.
        let body = |inst: &mut crate::tj3::TjInstance| {
            inst.set_error(
                "tj3LoadImage16: 16-bit image load not routed through the Rust shim yet",
                TJERR_FATAL,
            );
        };
        unsafe { with_handle(handle, body) };
        std::ptr::null_mut()
    })
}

// ---------------------------------------------------------------------------
// tj3SaveImage8 / 12 / 16
// ---------------------------------------------------------------------------

/// `tj3SaveImage8(handle, filename, buffer, width, pitch, height, pixelFormat)`.
///
/// Writes BMP (`.bmp` extension) or PPM/PGM (`.ppm` / `.pgm` /
/// fallback) using the Rust helpers in
/// `libjpeg_turbo_rs::api::image_io`. Returns 0 on success, `-1`
/// with an error installed on failure.
///
/// `pitch` is bytes per row in the input buffer. `pitch == 0` means
/// dense (`width * bytes_per_pixel`); a negative `pitch` is an error,
/// as upstream requires (`turbojpeg-mp.c:515-517`).
///
/// # Safety
///
/// C ABI entry point. `handle`, `filename`, `buffer` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3SaveImage8(
    handle: *mut c_void,
    filename: *const c_char,
    buffer: *const u8,
    width: c_int,
    pitch: c_int,
    height: c_int,
    pixel_format: c_int,
) -> c_int {
    crate::unwind_guard!(-1, {
        // Defined outside the `unsafe` block below so the body's own `unsafe`
        // blocks stay meaningful rather than nesting inside a blanket one.
        let body = |inst: &mut crate::tj3::TjInstance| -> c_int {
            if buffer.is_null() {
                inst.set_error("tj3SaveImage8: buffer is NULL", TJERR_FATAL);
                return -1;
            }
            if width <= 0 || height <= 0 {
                inst.set_error("tj3SaveImage8: width and height must be > 0", TJERR_FATAL);
                return -1;
            }
            // Upstream rejects a negative pitch alongside the other argument
            // checks, before it opens the output file
            // (`turbojpeg-mp.c:515-517`). This port instead folded it into the
            // "tight rows" default with `pitch <= 0`, so `-1` was quietly read
            // as "dense" and the caller got a file whose rows came from a
            // stride they had not asked for (P4-139). `pitch == 0` still means
            // dense — that is upstream's own convention
            // (`turbojpeg-mp.c:591`).
            if pitch < 0 {
                inst.set_error(
                    format!("tj3SaveImage8: pitch must not be negative (got {pitch})"),
                    TJERR_FATAL,
                );
                return -1;
            }
            let path: &str = match unsafe { cstr_to_path(filename) } {
                Some(p) => p,
                None => {
                    inst.set_error("tj3SaveImage8: filename is NULL or not UTF-8", TJERR_FATAL);
                    return -1;
                }
            };
            let pf: PixelFormat = match pixel_format_from_tj(pixel_format) {
                Some(p) => p,
                None => {
                    inst.set_error(
                        format!("tj3SaveImage8: unsupported TJPF code {pixel_format}"),
                        TJERR_FATAL,
                    );
                    return -1;
                }
            };

            let w: usize = width as usize;
            let h: usize = height as usize;
            let bpp: usize = pf.bytes_per_pixel();
            // Checked, because `row_dense * h` sizes a `from_raw_parts` below
            // and every factor is caller-supplied. `w * bpp` can wrap on
            // 32-bit, and the total can exceed `isize::MAX` on 64-bit for
            // `c_int::MAX`-square RGBA — both violate `from_raw_parts`'s
            // documented precondition rather than merely reading too little
            // (P4-137 criterion 5). `ImageLayout` is now where that chain
            // lives (P4-139). The row keeps its own arm: on 32-bit `w * bpp`
            // wraps long before `w * bpp * h` does, so folding the two would
            // lose the diagnostic naming the factor at fault.
            let row_dense: usize = match checked_span(&[w, bpp], "tj3SaveImage8 source row") {
                Ok(bytes) => bytes,
                Err(_) => {
                    inst.set_error(
                        "tj3SaveImage8: width * bytes_per_pixel overflows",
                        TJERR_FATAL,
                    );
                    return -1;
                }
            };
            let dense: ImageLayout = match ImageLayout::packed(w, h, bpp, "tj3SaveImage8 image") {
                Ok(layout) => layout,
                Err(_) => {
                    inst.set_error(
                        "tj3SaveImage8: image dimensions overflow the buffer size",
                        TJERR_FATAL,
                    );
                    return -1;
                }
            };
            let dense_total: usize = dense.total_bytes();
            let stride: usize = if pitch == 0 {
                row_dense
            } else {
                pitch as usize
            };
            if stride < row_dense {
                inst.set_error(
                    "tj3SaveImage8: pitch is smaller than width * bytes_per_pixel",
                    TJERR_FATAL,
                );
                return -1;
            }
            // The pitched source the caller actually owns. Its extent is
            // `(h-1)*stride + row_dense` — upstream reads
            // `&buffer[scanline * pitch]` for `width * ps` bytes
            // (`turbojpeg-mp.c:600-604`), so padding past the final row is not
            // the caller's to allocate.
            let src: ImageLayout =
                match ImageLayout::strided(w, h, bpp, stride, "tj3SaveImage8 source") {
                    Ok(layout) => layout,
                    Err(_) => {
                        inst.set_error(
                            "tj3SaveImage8: pitch * height overflows the buffer size",
                            TJERR_FATAL,
                        );
                        return -1;
                    }
                };

            // Repack into a dense buffer if pitch != width*bpp; the Rust
            // saver expects dense rows.
            let mut dense_bytes: Vec<u8> = if stride == row_dense {
                // SAFETY: caller asserts buffer holds at least
                // `stride * h = row_dense * h` valid bytes, and `dense_total`
                // is that product computed with checked arithmetic under the
                // `isize::MAX` bound `from_raw_parts` requires.
                unsafe { std::slice::from_raw_parts(buffer, dense_total).to_vec() }
            } else {
                let mut v: Vec<u8> = Vec::with_capacity(dense_total);
                for y in 0..h {
                    // SAFETY: caller asserts buffer holds `src`'s extent;
                    // `src.row_offset(y) + row_dense ≤ src.total_bytes()`.
                    let row: &[u8] = unsafe {
                        std::slice::from_raw_parts(buffer.add(src.row_offset(y)), row_dense)
                    };
                    v.extend_from_slice(row);
                }
                v
            };

            // Bottom-up row order: when the caller set TJPARAM_BOTTOMUP /
            // TJFLAG_BOTTOMUP, the supplied buffer is in bottom-to-top order;
            // flip it before handing to the Rust savers (which expect
            // top-to-bottom). Use the live `inst` borrow rather than
            // re-dereferencing `handle`, which would alias two
            // `&mut TjInstance` to the same allocation (UB under the
            // aliasing rules).
            if inst.bottom_up_flag() {
                flip_rows_in_place(&mut dense_bytes, row_dense);
            }

            // Choose effective format & buffer for downstream save. For BMP
            // outputs, upstream TurboJPEG's tj3SaveImage8 strips alpha /
            // padding from 4-bpp formats so the on-disk BMP is 24-bit. We
            // mirror that: convert RGBA/BGRA/RGBX/BGRX/ARGB/ABGR/XRGB/XBGR
            // down to 3-bpp RGB or BGR before invoking save_bmp. PPM/PGM and
            // PNG accept the original format.
            let lower: String = path.to_ascii_lowercase();
            let is_bmp_out: bool = lower.ends_with(".bmp");
            let is_png_out: bool = lower.ends_with(".png");

            // When the caller requested PNG output but the feature is compiled out,
            // return a descriptive error immediately — before any data shuffling.
            if is_png_out {
                #[cfg(not(feature = "png"))]
                {
                    inst.set_error(
                    "tj3SaveImage8: PNG support not enabled in this build (rebuild with --features png)",
                    TJERR_FATAL,
                );
                    return -1;
                }
            }

            let (effective_bytes, effective_pf): (Vec<u8>, PixelFormat) = if is_bmp_out && bpp == 4
            {
                let (stripped, dst_tj) = strip_alpha_to_3bpp(&dense_bytes, w, h, pixel_format);
                let pf3: PixelFormat = pixel_format_from_tj(dst_tj).unwrap_or(PixelFormat::Rgb);
                (stripped, pf3)
            } else {
                (dense_bytes, pf)
            };

            // Dispatch on extension. BMP for `.bmp`; PNG for `.png` (feature-gated);
            // otherwise PPM (matches upstream tj3SaveImage8's behaviour where
            // unrecognised extensions fall through to PPM/PGM).
            let res: libjpeg_turbo_rs::Result<()> = if is_bmp_out {
                libjpeg_turbo_rs::save_bmp(path, &effective_bytes, w, h, effective_pf)
            } else if is_png_out {
                #[cfg(feature = "png")]
                {
                    libjpeg_turbo_rs::save_png(path, &effective_bytes, w, h, effective_pf)
                }
                #[cfg(not(feature = "png"))]
                {
                    // Unreachable: the early-return above fires first. Keep the
                    // branch for exhaustiveness under all feature combinations.
                    Err(libjpeg_turbo_rs::JpegError::Unsupported(
                        "PNG support not enabled".into(),
                    ))
                }
            } else {
                libjpeg_turbo_rs::save_ppm(path, &effective_bytes, w, h, effective_pf)
            };
            match res {
                Ok(()) => 0,
                Err(e) => {
                    inst.set_error(
                        format!("tj3SaveImage8: write failed for {path}: {e}"),
                        TJERR_FATAL,
                    );
                    -1
                }
            }
        };

        // SAFETY: `with_handle` NULL-checks; the caller owns handle validity
        // and exclusivity per its contract.
        unsafe { with_handle(handle, body) }.unwrap_or(-1)
    })
}

/// `tj3SaveImage12(handle, filename, buffer, width, pitch, height, pixelFormat)`.
///
/// # Safety
///
/// C ABI entry point. `handle`, `_filename`, `_buffer` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3SaveImage12(
    handle: *mut c_void,
    _filename: *const c_char,
    _buffer: *const i16,
    _width: c_int,
    _pitch: c_int,
    _height: c_int,
    _pixel_format: c_int,
) -> c_int {
    crate::unwind_guard!(-1, {
        // SAFETY: `with_handle` NULL-checks; the caller owns handle validity
        // and exclusivity per its contract.
        let body = |inst: &mut crate::tj3::TjInstance| {
            inst.set_error(
                "tj3SaveImage12: 12-bit image save not routed through the Rust shim yet",
                TJERR_FATAL,
            );
        };
        unsafe { with_handle(handle, body) };
        -1
    })
}

/// `tj3SaveImage16(handle, filename, buffer, width, pitch, height, pixelFormat)`.
///
/// # Safety
///
/// C ABI entry point. `handle`, `_filename`, `_buffer` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3SaveImage16(
    handle: *mut c_void,
    _filename: *const c_char,
    _buffer: *const u16,
    _width: c_int,
    _pitch: c_int,
    _height: c_int,
    _pixel_format: c_int,
) -> c_int {
    crate::unwind_guard!(-1, {
        // SAFETY: as `tj3SaveImage12` above.
        let body = |inst: &mut crate::tj3::TjInstance| {
            inst.set_error(
                "tj3SaveImage16: 16-bit image save not routed through the Rust shim yet",
                TJERR_FATAL,
            );
        };
        unsafe { with_handle(handle, body) };
        -1
    })
}

// Silence "unused" warning on `libc_free` import in some build
// configurations; `libc_free` is a public crate helper used by other
// modules and may not appear in this file's symbol use.
#[allow(dead_code)]
const _IO_FREE_KEEPALIVE: unsafe fn(*mut u8) = libc_free;

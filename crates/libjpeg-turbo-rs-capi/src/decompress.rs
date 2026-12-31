//! `tj3Decompress8` — 8-bit JPEG decompression entry point.
//!
//! Signature (from `turbojpeg.h`):
//! ```c
//! int tj3Decompress8(tjhandle handle, const unsigned char *jpegBuf,
//!                    size_t jpegSize, unsigned char *dstBuf,
//!                    int pitch, int pixelFormat);
//! ```
//!
//! Unlike `tj3Compress8`, the destination buffer here is **owned by the
//! caller** — we write into it. Callers typically invoke
//! `tj3DecompressHeader` first to learn the image dimensions, then
//! allocate `width * height * bpp(pf)` bytes for `dstBuf`.
//!
//! `pitch == 0` means "tightly packed" (`width * bpp`).
//!
//! Behavior contract:
//! - Returns 0 on success, -1 on failure.
//! - Once the header is read — on success, and on a failure after it — the
//!   handle holds the thirteen parameters upstream's `setDecompParameters`
//!   publishes (`turbojpeg.c:514-536`), all of them the frame header's.

use std::ffi::{c_int, c_void};

use libjpeg_turbo_rs::common::layout::ImageLayout;
use libjpeg_turbo_rs::tj3::TjParam;
use libjpeg_turbo_rs::{CropRegion, PixelFormat, ScalingFactor};

use crate::convert::pixel_format_from_tj;
use crate::tj3::{with_handle, TjInstance, TJERR_FATAL};

/// `tj3Decompress8(handle, jpegBuf, jpegSize, dstBuf, pitch, pixelFormat)
///   -> int`.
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
pub unsafe extern "C" fn tj3Decompress8(
    handle: *mut c_void,
    jpeg_buf: *const u8,
    jpeg_size: usize,
    dst_buf: *mut u8,
    pitch: c_int,
    pixel_format: c_int,
) -> c_int {
    crate::unwind_guard!(-1, {
        // SAFETY: the caller's contract, passed on unchanged.
        unsafe {
            decompress8_within(
                handle,
                jpeg_buf,
                jpeg_size,
                dst_buf,
                pitch,
                pixel_format,
                None,
            )
        }
    })
}

/// The size `turbojpeg.h:2079-2098` has a caller provide `dstBuf` for: the
/// cropping region's, or the frame's at the scaling factor. A lossless frame
/// takes no factor.
fn documented_size(
    frame: (usize, usize),
    lossless: bool,
    factor: ScalingFactor,
    region: Option<CropRegion>,
) -> (usize, usize) {
    match region {
        Some(region) => (region.width, region.height),
        None if lossless => frame,
        None => (factor.scale_dim(frame.0), factor.scale_dim(frame.1)),
    }
}

/// Whether the image that `entry_point` decoded has the size its caller
/// provided for; if not, the error is recorded on the handle.
///
/// A `tj3Decompress*` call does not say how large `dstBuf` is, so the size
/// that `turbojpeg.h` documents is all there is to hold the write to. Each of
/// the three checks it right before its first write: a decoder that leaves
/// the factor or the region out, as the 12-bit one did, is an error then and
/// not an overrun (P4-352).
pub(crate) fn has_documented_size(
    inst: &mut TjInstance,
    entry_point: &str,
    decoded: (usize, usize),
) -> bool {
    #[cfg(test)]
    let decoded: (usize, usize) = (decoded.0 + tests::SURPLUS_COLUMNS.get(), decoded.1);
    let dimension = |param: TjParam| usize::try_from(inst.inner.get(param)).unwrap_or(0);
    let documented: (usize, usize) = documented_size(
        (dimension(TjParam::Width), dimension(TjParam::Height)),
        inst.inner.get(TjParam::Lossless) != 0,
        inst.inner.scaling_factor(),
        inst.inner.cropping_region(),
    );
    if decoded == documented {
        return true;
    }
    inst.set_error(
        format!(
            "{entry_point}: the decoded image is {}x{}, but the handle asks for {}x{}",
            decoded.0, decoded.1, documented.0, documented.1
        ),
        TJERR_FATAL,
    );
    false
}

/// [`tj3Decompress8`] into a buffer that is known to hold `largest` pixels.
///
/// `tj3Decompress8` is not told how large its buffer is, and passes `None`:
/// [`has_documented_size`] is its bound. `tjDecompress2` is told, in its
/// `width` and `height`, and passes them on here. The decoded size is compared
/// with them right before the first write, so a factor that was chosen or
/// applied wrongly is an error and not an overrun (P4-351).
///
/// # Safety
///
/// That of [`tj3Decompress8`].
pub(crate) unsafe fn decompress8_within(
    handle: *mut c_void,
    jpeg_buf: *const u8,
    jpeg_size: usize,
    dst_buf: *mut u8,
    pitch: c_int,
    pixel_format: c_int,
    largest: Option<(usize, usize)>,
) -> c_int {
    crate::unwind_guard!(-1, {
        // Defined outside the `unsafe` block below so the body's own `unsafe`
        // blocks stay meaningful rather than nesting inside a blanket one.
        let body = |inst: &mut crate::tj3::TjInstance| -> c_int {
            if jpeg_buf.is_null() {
                inst.set_error("tj3Decompress8: jpegBuf is NULL", TJERR_FATAL);
                return -1;
            }
            if dst_buf.is_null() {
                inst.set_error("tj3Decompress8: dstBuf is NULL", TJERR_FATAL);
                return -1;
            }
            if jpeg_size < 2 {
                inst.set_error(
                    format!("tj3Decompress8: jpegSize {jpeg_size} too small"),
                    TJERR_FATAL,
                );
                return -1;
            }
            if pitch < 0 {
                inst.set_error(
                    format!("tj3Decompress8: pitch must be non-negative (got {pitch})"),
                    TJERR_FATAL,
                );
                return -1;
            }

            let pf: PixelFormat = match pixel_format_from_tj(pixel_format) {
                Some(p) => p,
                None => {
                    inst.set_error(
                        format!("tj3Decompress8: unsupported TJPF {pixel_format}"),
                        TJERR_FATAL,
                    );
                    return -1;
                }
            };

            // SAFETY: caller asserts `jpeg_buf` is valid for `jpeg_size` bytes.
            let jpeg: &[u8] = unsafe { std::slice::from_raw_parts(jpeg_buf, jpeg_size) };

            // The Rust-side `decompress` returns an `Image` with a dense row-
            // major data buffer, and publishes the thirteen header parameters
            // `setDecompParameters` writes (`turbojpeg.c:514-536`), the JPEG
            // colour space among them. It does not read TJPARAM_COLORSPACE, so
            // nothing is overridden around the call: an earlier version set it
            // to the requested format's and restored the caller's value
            // afterwards, which overwrote the published colour space with a
            // stale one (P4-199, #620).
            let img = match inst.inner.decompress(jpeg) {
                Ok(i) => i,
                Err(e) => {
                    inst.set_error(format!("tj3Decompress8: {e}"), TJERR_FATAL);
                    return -1;
                }
            };

            // Reconcile the decoder's output pixel format with the caller's
            // request. The Rust `decompress()` selects based on ColorSpace, but
            // only returns a limited subset of formats. We repack into the
            // caller's format when the two don't already match.
            let out_format: PixelFormat = img.pixel_format;
            let dst_bpp: usize = pf.bytes_per_pixel();
            let w: usize = img.width;
            let h: usize = img.height;

            if !has_documented_size(inst, "tj3Decompress8", (w, h)) {
                return -1;
            }
            if let Some((width, height)) = largest {
                if w > width || h > height {
                    inst.set_error(
                        format!(
                            "tj3Decompress8: the decoded image is {w}x{h}, but the buffer holds \
                             {width}x{height}"
                        ),
                        TJERR_FATAL,
                    );
                    return -1;
                }
            }

            let effective_pitch: usize = if pitch == 0 {
                w * dst_bpp
            } else {
                pitch as usize
            };
            if effective_pitch < w * dst_bpp {
                inst.set_error(
                    format!(
                        "tj3Decompress8: pitch {effective_pitch} smaller than width*bpp ({})",
                        w * dst_bpp
                    ),
                    TJERR_FATAL,
                );
                return -1;
            }

            // The destination span is `pitch * (h - 1) + w * bpp`: every row
            // but the last is a full pitch, and the last needs only its own
            // pixels. That is all upstream addresses — `row_pointer[i] =
            // &dstBuf[i * pitch]` with `output_width * ps` samples written
            // through each (`turbojpeg-mp.c:242-246`) — so a caller may
            // allocate exactly that much, even though `turbojpeg.h` says the
            // buffer "should normally be `pitch * destinationHeight`". Sizing
            // the slice at `pitch * h`, as this site did, formed a reference
            // over the last row's padding, which such a caller never
            // allocated (P4-193, #612). `ImageLayout::strided` owns the rule,
            // as it does for `tj3Compress8`'s source and the 12-/16-bit
            // destinations, and proves the total fits `isize::MAX` — so an
            // error here can only be the overflow; the short pitch was
            // refused above with its own message.
            let dst_layout: ImageLayout = match ImageLayout::strided(
                w,
                h,
                dst_bpp,
                effective_pitch,
                "tj3Decompress8 destination",
            ) {
                Ok(layout) => layout,
                Err(_) => {
                    inst.set_error("tj3Decompress8: pitch * height overflows", TJERR_FATAL);
                    return -1;
                }
            };

            // Pixel format adaptation. We implement the format pairs common in
            // real-world C clients (Pillow, ImageMagick): request any RGB/BGR
            // variant and receive RGB/Gray from the decoder. The repack loop
            // rearranges channels row-by-row directly into `dst_buf`, writing
            // `w * bpp` bytes at each row's offset, so every write lands inside
            // `dst_layout`'s extent — and one that did not would panic on the
            // slice's bounds check, which the unwind guard reports as -1,
            // rather than write out of bounds.
            //
            // SAFETY: the caller guarantees `dst_buf` is valid for the bytes
            // upstream's row pointers address (`turbojpeg-mp.c:242-246`),
            // which is exactly `dst_layout`'s extent, and `ImageLayout` proved
            // that extent fits `isize::MAX` — `from_raw_parts_mut`'s own
            // precondition.
            let dst: &mut [u8] =
                unsafe { std::slice::from_raw_parts_mut(dst_buf, dst_layout.total_bytes()) };

            if let Err(e) =
                repack_into_pitched(&img.data, out_format, w, h, pf, dst, effective_pitch)
            {
                inst.set_error(format!("tj3Decompress8: {e}"), TJERR_FATAL);
                return -1;
            }

            inst.clear_error();
            0
        };

        // SAFETY: `with_handle` NULL-checks; the caller owns handle validity
        // and exclusivity per its contract.
        unsafe { with_handle(handle, body) }.unwrap_or(-1)
    })
}

/// Repack an `Image` from `src_fmt` into the caller's `dst_fmt` with the
/// specified destination pitch. Only the channel permutations our decoder
/// actually emits plus Gray/CMYK passthrough are supported; everything
/// else returns a descriptive error so upstream tooling can surface the
/// gap instead of writing garbage bytes.
fn repack_into_pitched(
    src: &[u8],
    src_fmt: PixelFormat,
    w: usize,
    h: usize,
    dst_fmt: PixelFormat,
    dst: &mut [u8],
    dst_pitch: usize,
) -> Result<(), String> {
    let src_bpp: usize = src_fmt.bytes_per_pixel();
    let dst_bpp: usize = dst_fmt.bytes_per_pixel();
    let row_bytes: usize = w * dst_bpp;

    // Fast path: identical formats and dense pitch.
    if src_fmt == dst_fmt && dst_pitch == row_bytes && src.len() == w * src_bpp * h {
        dst[..src.len()].copy_from_slice(src);
        return Ok(());
    }

    // Grayscale-out with grayscale source: per-row memcpy.
    if src_fmt == PixelFormat::Grayscale && dst_fmt == PixelFormat::Grayscale {
        for row in 0..h {
            let s: &[u8] = &src[row * w..(row + 1) * w];
            let d: &mut [u8] = &mut dst[row * dst_pitch..row * dst_pitch + w];
            d.copy_from_slice(s);
        }
        return Ok(());
    }

    // CMYK passthrough.
    if src_fmt == PixelFormat::Cmyk && dst_fmt == PixelFormat::Cmyk {
        for row in 0..h {
            let s: &[u8] = &src[row * w * 4..(row + 1) * w * 4];
            let d: &mut [u8] = &mut dst[row * dst_pitch..row * dst_pitch + w * 4];
            d.copy_from_slice(s);
        }
        return Ok(());
    }

    // Grayscale source -> RGB-family destination: replicate the gray sample
    // into R, G, and B channels. Matches libjpeg-turbo's automatic
    // grayscale-to-RGB expansion (`jdcolor.c` `gray_rgb_convert`) and is the
    // path tjunittest exercises when decoding a gray JPEG into TJPF_RGB et al.
    if src_fmt == PixelFormat::Grayscale {
        if let (Some(dst_r), Some(dst_g), Some(dst_b)) = (
            dst_fmt.red_offset(),
            dst_fmt.green_offset(),
            dst_fmt.blue_offset(),
        ) {
            for row in 0..h {
                let s_row: &[u8] = &src[row * w..(row + 1) * w];
                let d_row_start: usize = row * dst_pitch;
                for (x, &g_val) in s_row.iter().enumerate() {
                    let dp: usize = d_row_start + x * dst_bpp;
                    // Initialize all destination bytes to 0xFF so any X/A
                    // padding byte defaults to opaque, matching the
                    // RGB->RGB-family path below.
                    for k in 0..dst_bpp {
                        dst[dp + k] = 0xFF;
                    }
                    dst[dp + dst_r] = g_val;
                    dst[dp + dst_g] = g_val;
                    dst[dp + dst_b] = g_val;
                }
            }
            return Ok(());
        }
    }

    // Extract RGB from the source pixel using its channel offsets, then
    // write to the destination in the requested order. This handles every
    // RGB/BGR/alpha/padding permutation in `PixelFormat`.
    let (src_r, src_g, src_b) = match (
        src_fmt.red_offset(),
        src_fmt.green_offset(),
        src_fmt.blue_offset(),
    ) {
        (Some(r), Some(g), Some(b)) => (r, g, b),
        _ => {
            return Err(format!(
                "unsupported source pixel format {src_fmt:?} for repack"
            ));
        }
    };

    let (dst_r, dst_g, dst_b) = match (
        dst_fmt.red_offset(),
        dst_fmt.green_offset(),
        dst_fmt.blue_offset(),
    ) {
        (Some(r), Some(g), Some(b)) => (r, g, b),
        _ => {
            return Err(format!(
                "unsupported destination pixel format {dst_fmt:?} for repack"
            ));
        }
    };

    for row in 0..h {
        let src_row_start: usize = row * w * src_bpp;
        let dst_row_start: usize = row * dst_pitch;
        for x in 0..w {
            let sp: usize = src_row_start + x * src_bpp;
            let dp: usize = dst_row_start + x * dst_bpp;
            // Zero any padding/alpha byte in the destination.
            for k in 0..dst_bpp {
                dst[dp + k] = 0xFF; // alpha defaults to fully opaque
            }
            dst[dp + dst_r] = src[sp + src_r];
            dst[dp + dst_g] = src[sp + src_g];
            dst[dp + dst_b] = src[sp + src_b];
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// P4-351: the bound is checked against what was decoded, whatever chose
    /// the scaling factor. Nothing else stands between a wrong choice and the
    /// caller's buffer.
    #[test]
    fn an_image_larger_than_the_buffer_is_refused_before_the_first_write() {
        let (width, height): (usize, usize) = (24, 17);
        let rgb: Vec<u8> = (0..width * height * 3).map(|i: usize| i as u8).collect();
        let jpeg: Vec<u8> = libjpeg_turbo_rs::Encoder::new(&rgb, width, height, PixelFormat::Rgb)
            .encode()
            .expect("encode");
        let decode = |largest: Option<(usize, usize)>| -> (c_int, Vec<u8>) {
            let mut buffer: Vec<u8> = vec![0xA5; width * height * 3];
            let handle: *mut c_void = crate::tj3::tj3Init(1);
            // SAFETY: a live handle and stream, and a buffer for the whole
            // image, whatever `largest` says about it.
            let rc: c_int = unsafe {
                let rc: c_int = decompress8_within(
                    handle,
                    jpeg.as_ptr(),
                    jpeg.len(),
                    buffer.as_mut_ptr(),
                    0,
                    0,
                    largest,
                );
                crate::tj3::tj3Destroy(handle);
                rc
            };
            (rc, buffer)
        };
        let whole: (c_int, Vec<u8>) = decode(None);
        assert_eq!(whole.0, 0);
        assert_eq!(decode(Some((width, height))), whole);
        assert_eq!(decode(Some((width + 1, height + 1))), whole);
        for too_small in [(width - 1, height), (width, height - 1), (0, 0)] {
            let (rc, buffer): (c_int, Vec<u8>) = decode(Some(too_small));
            assert_eq!(rc, -1, "{too_small:?}");
            assert!(
                buffer.iter().all(|&byte: &u8| byte == 0xA5),
                "{too_small:?} was refused after a write"
            );
        }
    }

    /// `turbojpeg.h:2079-2098`, as `TJSCALED` rounds.
    #[test]
    fn the_documented_size_is_the_regions_or_the_scaled_frames() {
        let half: ScalingFactor = ScalingFactor::try_new(1, 2).expect("a table entry");
        let double: ScalingFactor = ScalingFactor::try_new(2, 1).expect("a table entry");
        let one: ScalingFactor = ScalingFactor::default();
        let region: CropRegion = CropRegion {
            x: 8,
            y: 1,
            width: 5,
            height: 3,
        };
        let frame: (usize, usize) = (33, 21);
        assert_eq!(documented_size(frame, false, one, None), (33, 21));
        assert_eq!(documented_size(frame, false, half, None), (17, 11));
        assert_eq!(documented_size(frame, false, double, None), (66, 42));
        assert_eq!(documented_size(frame, true, half, None), (33, 21));
        assert_eq!(documented_size(frame, false, half, Some(region)), (5, 3));
    }

    /// P4-352: the last check before the three `tj3Decompress*` functions
    /// write, whatever the decoder did with the factor and the region.
    #[test]
    fn an_image_of_another_size_than_the_handle_asks_for_is_refused() {
        let (width, height): (usize, usize) = (24, 17);
        let rgb: Vec<u8> = vec![90; width * height * 3];
        let jpeg: Vec<u8> = libjpeg_turbo_rs::Encoder::new(&rgb, width, height, PixelFormat::Rgb)
            .encode()
            .expect("encode");
        let mut inst: TjInstance = TjInstance::new(1);
        inst.inner.decompress_header(&jpeg).expect("header");
        assert!(has_documented_size(&mut inst, "test", (24, 17)));
        assert!(!has_documented_size(&mut inst, "test", (24, 18)));
        inst.inner.set_scaling_factor(1, 2).expect("a table entry");
        assert!(has_documented_size(&mut inst, "test", (12, 9)));
        inst.clear_error();
        assert!(!has_documented_size(&mut inst, "test", (24, 17)));
        assert_eq!(
            inst.current_error(),
            c"test: the decoded image is 24x17, but the handle asks for 12x9"
        );
    }

    thread_local! {
        /// Columns that [`has_documented_size`] sees on top of the decoded ones.
        pub(super) static SURPLUS_COLUMNS: std::cell::Cell<usize> =
            const { std::cell::Cell::new(0) };
    }

    /// Each `tj3Decompress*` asks [`has_documented_size`] before it writes, and
    /// takes no for an answer. No file is known for which a decoder returns
    /// another size than the handle asks for, so the check is told of one
    /// column too many.
    #[test]
    fn every_decompressor_asks_before_its_first_write() {
        use crate::precision::{tj3Decompress12, tj3Decompress16};
        use crate::tj3::{tj3Destroy, tj3GetErrorStr, tj3Init};
        use libjpeg_turbo_rs::precision::{compress_12bit, compress_16bit};

        const WIDTH: usize = 24;
        const HEIGHT: usize = 17;
        const TJINIT_DECOMPRESS: c_int = 1;
        const TJPF_GRAY: c_int = 6;
        const UNTOUCHED: u16 = 0xA5A5;
        let gray: Vec<u8> = vec![90; WIDTH * HEIGHT];
        let eight: Vec<u8> =
            libjpeg_turbo_rs::Encoder::new(&gray, WIDTH, HEIGHT, PixelFormat::Grayscale)
                .encode()
                .expect("an 8-bit file");
        let twelve: Vec<u8> = compress_12bit(
            &vec![900; WIDTH * HEIGHT],
            WIDTH,
            HEIGHT,
            1,
            90,
            libjpeg_turbo_rs::Subsampling::S444,
        )
        .expect("a 12-bit file");
        let sixteen: Vec<u8> = compress_16bit(&vec![900; WIDTH * HEIGHT], WIDTH, HEIGHT, 1, 1, 0)
            .expect("a 16-bit file");
        for (precision, jpeg) in [(8, &eight), (12, &twelve), (16, &sixteen)] {
            let decompress = |surplus: usize| -> (c_int, String, bool) {
                let mut block: Vec<u16> = vec![UNTOUCHED; WIDTH * HEIGHT];
                let (file, size): (*const u8, usize) = (jpeg.as_ptr(), jpeg.len());
                let rows: *mut u16 = block.as_mut_ptr();
                SURPLUS_COLUMNS.set(surplus);
                // SAFETY: a live handle and file, and a block for the whole
                // image at two bytes a sample.
                let (rc, text): (c_int, String) = unsafe {
                    let handle: *mut c_void = tj3Init(TJINIT_DECOMPRESS);
                    let rc: c_int = match precision {
                        8 => tj3Decompress8(handle, file, size, rows.cast(), 0, TJPF_GRAY),
                        12 => tj3Decompress12(handle, file, size, rows.cast(), 0, TJPF_GRAY),
                        _ => tj3Decompress16(handle, file, size, rows, 0, TJPF_GRAY),
                    };
                    let text: String = std::ffi::CStr::from_ptr(tj3GetErrorStr(handle))
                        .to_string_lossy()
                        .into_owned();
                    tj3Destroy(handle);
                    (rc, text)
                };
                SURPLUS_COLUMNS.set(0);
                (rc, text, block.iter().all(|&s: &u16| s == UNTOUCHED))
            };
            let (rc, text, untouched): (c_int, String, bool) = decompress(0);
            assert_eq!((rc, untouched), (0, false), "{precision} bits: {text}");
            let refusal: String = format!(
                "tj3Decompress{precision}: the decoded image is 25x17, but the handle asks for 24x17"
            );
            assert_eq!(decompress(1), (-1, refusal, true));
        }
    }

    fn gray_src(samples: &[u8]) -> Vec<u8> {
        samples.to_vec()
    }

    #[test]
    fn gray_to_rgb_replicates_luma_into_three_channels() {
        // 4x1 gray ramp; each pixel must land in R,G,B.
        let src: Vec<u8> = gray_src(&[10, 80, 150, 220]);
        let mut dst: Vec<u8> = vec![0; 4 * 3];
        repack_into_pitched(
            &src,
            PixelFormat::Grayscale,
            4,
            1,
            PixelFormat::Rgb,
            &mut dst,
            12,
        )
        .expect("gray->rgb must succeed");
        // Each gray sample replicated into all three RGB bytes.
        assert_eq!(
            dst,
            vec![10, 10, 10, 80, 80, 80, 150, 150, 150, 220, 220, 220]
        );
    }

    #[test]
    fn gray_to_bgr_replicates_luma_into_three_channels() {
        // BGR has the same layout for monochrome input — order doesn't matter
        // when R==G==B. Confirms the branch fires for both color orderings.
        let src: Vec<u8> = gray_src(&[5, 250]);
        let mut dst: Vec<u8> = vec![0; 2 * 3];
        repack_into_pitched(
            &src,
            PixelFormat::Grayscale,
            2,
            1,
            PixelFormat::Bgr,
            &mut dst,
            6,
        )
        .expect("gray->bgr must succeed");
        assert_eq!(dst, vec![5, 5, 5, 250, 250, 250]);
    }

    #[test]
    fn gray_to_rgba_sets_alpha_opaque() {
        // 4-bpp destinations get 0xFF in the unused (X/A) lane to match the
        // RGB->RGB-family path's "alpha defaults to fully opaque" convention.
        let src: Vec<u8> = gray_src(&[42]);
        let mut dst: Vec<u8> = vec![0; 4];
        repack_into_pitched(
            &src,
            PixelFormat::Grayscale,
            1,
            1,
            PixelFormat::Rgba,
            &mut dst,
            4,
        )
        .expect("gray->rgba must succeed");
        // R, G, B = 42, A = 0xFF.
        assert_eq!(dst, vec![42, 42, 42, 0xFF]);
    }

    #[test]
    fn gray_to_xrgb_sets_padding_byte_opaque() {
        // X is the leading byte for XRGB; verify our 0xFF init covers it.
        let src: Vec<u8> = gray_src(&[99]);
        let mut dst: Vec<u8> = vec![0; 4];
        repack_into_pitched(
            &src,
            PixelFormat::Grayscale,
            1,
            1,
            PixelFormat::Xrgb,
            &mut dst,
            4,
        )
        .expect("gray->xrgb must succeed");
        // X = 0xFF, then R, G, B = 99.
        assert_eq!(dst, vec![0xFF, 99, 99, 99]);
    }

    #[test]
    fn gray_to_abgr_handles_alpha_first_layout() {
        let src: Vec<u8> = gray_src(&[7, 200]);
        let mut dst: Vec<u8> = vec![0; 2 * 4];
        repack_into_pitched(
            &src,
            PixelFormat::Grayscale,
            2,
            1,
            PixelFormat::Abgr,
            &mut dst,
            8,
        )
        .expect("gray->abgr must succeed");
        // ABGR layout: A, B, G, R.
        assert_eq!(dst, vec![0xFF, 7, 7, 7, 0xFF, 200, 200, 200]);
    }

    #[test]
    fn gray_to_rgb_with_padded_pitch_writes_only_within_row_bytes() {
        // Pitch larger than w*bpp: the trailing pad bytes must remain whatever
        // was there before (we never touch them). Initialize dst with a known
        // sentinel and verify only the active row region got rewritten.
        // 2x2 gray source: row0=[1,2], row1=[3,4].
        let src: Vec<u8> = gray_src(&[1, 2, 3, 4]);
        let mut dst: Vec<u8> = vec![0xAA; 2 * 8]; // pitch=8, row only needs 6
        repack_into_pitched(
            &src,
            PixelFormat::Grayscale,
            2,
            2,
            PixelFormat::Rgb,
            &mut dst,
            8,
        )
        .expect("gray->rgb with padded pitch must succeed");
        // First row: pixels 1,2 -> offsets 0..6, padding bytes 6..8 stay 0xAA.
        // Second row: pixels 3,4 -> offsets 8..14, padding 14..16 stay 0xAA.
        assert_eq!(&dst[0..6], &[1, 1, 1, 2, 2, 2]);
        assert_eq!(&dst[6..8], &[0xAA, 0xAA]);
        assert_eq!(&dst[8..14], &[3, 3, 3, 4, 4, 4]);
        assert_eq!(&dst[14..16], &[0xAA, 0xAA]);
    }
}

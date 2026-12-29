// libjpeg-turbo-rs: alloc prelude (no_std support, issue #356)
/// 12-bit raw data encode/decode API.
///
/// Provides functions to encode JPEG from pre-downsampled 12-bit component
/// planes and decode JPEG to raw 12-bit component planes, bypassing color
/// conversion and chroma upsampling/downsampling.
///
/// This mirrors `jpeg12_write_raw_data()` / `jpeg12_read_raw_data()` from
/// libjpeg-turbo's 12-bit build (`jcapistd.c` / `jdapistd.c`).
use crate::common::error::{DecodeWarning, JpegError, Result};
use crate::common::layout::checked_span;
use crate::common::types::{DecodeLimits, Subsampling};
#[allow(unused_imports)]
use alloc::{format, vec};
#[allow(unused_imports)]
use alloc::{string::ToString, vec::Vec};

/// Decoded 12-bit raw component plane data.
///
/// Contains separate planes for each component at their native (potentially
/// subsampled) resolution. No color conversion or upsampling is performed.
/// For a 4:2:0 12-bit JPEG the Y plane is at full resolution while Cb and
/// Cr are at half resolution in each dimension.
#[derive(Debug, Clone)]
pub struct RawImage12 {
    /// Component plane data as 12-bit samples (0–4095).
    /// `planes[0]` is Y (or the single grayscale component),
    /// `planes[1]` is Cb, `planes[2]` is Cr.
    pub planes: Vec<Vec<i16>>,
    /// Width of each plane in samples (MCU-aligned).
    pub plane_widths: Vec<usize>,
    /// Height of each plane in rows (MCU-aligned).
    pub plane_heights: Vec<usize>,
    /// Original image width in pixels.
    pub width: usize,
    /// Original image height in pixels.
    pub height: usize,
    /// Number of color components (1 for grayscale, 3 for YCbCr).
    pub num_components: usize,
}

// ============================================================
// decompress_raw_12
// ============================================================

/// Decompress a 12-bit JPEG to raw downsampled component planes.
///
/// Supports a single sequential Huffman scan. Progressive, multi-scan and
/// arithmetic streams return [`JpegError::Unsupported`].
///
/// Returns separate i16 planes for each component at their native (potentially
/// subsampled) resolution. No color conversion or upsampling is performed —
/// the caller receives the exact post-IDCT, post-dequant, level-shifted values.
///
/// This mirrors libjpeg-turbo's `jpeg12_read_raw_data()`.
///
/// # Arguments
/// * `data` - Complete JPEG file data (must be a 12-bit / precision=12 JPEG)
///
/// # Errors
/// Returns an error if the JPEG is not 12-bit precision, is lossless,
/// or the bitstream is corrupt — including entropy-coded data that ends
/// before the last MCU ([`JpegError::UnexpectedEof`]), which
/// [`decompress_raw_12_lenient`] decodes as djpeg does instead.
pub fn decompress_raw_12(data: &[u8]) -> Result<RawImage12> {
    decompress_raw_12_impl(data, false, &mut Vec::new())
}

/// [`decompress_raw_12`] that recovers from entropy-coded data ending before
/// the last MCU, as djpeg does (`JWRN_HIT_MARKER`): every MCU after the end,
/// up to the next restart marker, is mid-grey (2048), and the returned
/// warnings include [`DecodeWarning::TruncatedData`]. Other corruption is
/// still an error (P4-254).
pub fn decompress_raw_12_lenient(data: &[u8]) -> Result<(RawImage12, Vec<DecodeWarning>)> {
    let mut warnings: Vec<DecodeWarning> = Vec::new();
    let image: RawImage12 = decompress_raw_12_impl(data, true, &mut warnings)?;
    Ok((image, warnings))
}

fn decompress_raw_12_impl(
    data: &[u8],
    lenient: bool,
    warnings: &mut Vec<DecodeWarning>,
) -> Result<RawImage12> {
    // Preserve the raw entry point's scan-only policy. Geometry and
    // allocator limits still apply to each padded component plane.
    let limits = DecodeLimits {
        max_width: usize::MAX,
        max_height: usize::MAX,
        max_pixels: u64::MAX,
        ..DecodeLimits::default()
    };
    crate::decode::precision12::raw(data, &limits, lenient, warnings)
}

// ============================================================
// compress_raw_12
// ============================================================

/// Encode JPEG from raw downsampled 12-bit component data.
///
/// Each plane is a separate component at its native (subsampled) resolution
/// with samples in the range 0–4095. This bypasses color conversion and
/// downsampling — the caller provides data already in the YCbCr (or
/// grayscale) color space at the correct subsampled dimensions.
///
/// This mirrors libjpeg-turbo's `jpeg12_write_raw_data()`.
///
/// # Arguments
/// * `planes` - Component plane data as i16 samples (0–4095);
///   Y, Cb, Cr for color; just Y for grayscale
/// * `plane_widths` - Width of each plane in samples
/// * `plane_heights` - Height of each plane in rows
/// * `image_width` - Full image width in pixels
/// * `image_height` - Full image height in pixels
/// * `quality` - JPEG quality factor (1–100)
/// * `subsampling` - Chroma subsampling mode
///
/// # Errors
/// Returns an error if plane counts or dimensions are inconsistent with the
/// subsampling mode, or if any plane buffer is too small for its declared
/// dimensions.
#[allow(clippy::too_many_arguments)]
pub fn compress_raw_12(
    planes: &[&[i16]],
    plane_widths: &[usize],
    plane_heights: &[usize],
    image_width: usize,
    image_height: usize,
    quality: u8,
    subsampling: Subsampling,
) -> Result<Vec<u8>> {
    crate::encode::precision12::dimensions(image_width, image_height)?;
    if planes.len() != plane_widths.len() || planes.len() != plane_heights.len() {
        return Err(JpegError::CorruptData(
            "planes, plane_widths, and plane_heights must have the same length".to_string(),
        ));
    }

    let is_grayscale: bool = planes.len() == 1;
    if is_grayscale && subsampling != Subsampling::S444 {
        return Err(JpegError::CorruptData(format!(
            "1 plane (grayscale) is only valid with S444 subsampling, got {:?}",
            subsampling
        )));
    }
    if !is_grayscale && planes.len() != 3 {
        return Err(JpegError::CorruptData(format!(
            "expected 1 (grayscale) or 3 (YCbCr) planes, got {}",
            planes.len()
        )));
    }

    let (h_samp, v_samp): (u8, u8) = subsampling.sampling_factors();

    if plane_widths[0] < image_width || plane_heights[0] < image_height {
        return Err(JpegError::CorruptData(format!(
            "Y plane dimensions {}x{} are smaller than image dimensions {}x{}",
            plane_widths[0], plane_heights[0], image_width, image_height
        )));
    }

    if !is_grayscale {
        let expected_cb_w: usize = image_width.div_ceil(h_samp as usize);
        let expected_cb_h: usize = image_height.div_ceil(v_samp as usize);

        for comp_idx in 1..3 {
            let comp_name: &str = if comp_idx == 1 { "Cb" } else { "Cr" };
            if plane_widths[comp_idx] < expected_cb_w || plane_heights[comp_idx] < expected_cb_h {
                return Err(JpegError::CorruptData(format!(
                    "{} plane dimensions {}x{} are smaller than required {}x{} for {:?} subsampling",
                    comp_name,
                    plane_widths[comp_idx],
                    plane_heights[comp_idx],
                    expected_cb_w,
                    expected_cb_h,
                    subsampling
                )));
            }
        }
    }

    // Same shape as `compress_raw`'s 8-bit loop: the plane dimensions are the
    // caller's, so the product must be checked before it can bound anything.
    // The span is in *samples* because `plane.len()` is — each is one `i16`,
    // and a sample count that fits `isize::MAX` cannot exceed a slice that
    // already exists (P4-139 chunk 2).
    for (i, plane) in planes.iter().enumerate() {
        let expected_size: usize = checked_span(
            &[plane_widths[i], plane_heights[i]],
            "12-bit raw component plane",
        )?;
        if plane.len() < expected_size {
            return Err(JpegError::BufferTooSmall {
                need: expected_size,
                got: plane.len(),
            });
        }
    }

    crate::encode::precision12::raw(
        planes,
        plane_widths,
        plane_heights,
        image_width,
        image_height,
        quality,
        subsampling,
    )
}

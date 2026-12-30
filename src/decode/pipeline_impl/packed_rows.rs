use super::{color::HalfChromaRows, Decoder, RawStreamState};
use crate::api::raw_strips::RawGeometry;
use crate::common::error::{JpegError, Result};
use crate::common::layout::checked_span;
use crate::common::try_alloc::try_zeroed_bytes;
use crate::common::types::{ColorSpace, DecodeLimits, FrameHeader, PixelFormat};
use alloc::{string::String, vec::Vec};

/// Decode packed RGB rows without allocating a full decoded image.
///
/// Supports 8-bit single-scan Huffman YCbCr in standard 4:2:0 or 4:4:4 only.
/// Unsupported formats return [`JpegError::Unsupported`] before emitting rows;
/// there is no hidden whole-frame fallback. The borrowed JPEG input remains in
/// memory, and decoder pixel scratch is proportional to image width, not image
/// height. For compatibility this uses the default RGB conversion and fancy
/// chroma upsampling (falling back to box replication when chroma width is at
/// most 2, matching the standard decoder), without crop, scale, EXIF rotation,
/// or ICC conversion.
///
/// The callback borrows a reused row buffer (`width * 3` bytes). Returning an
/// error from the callback stops decoding and propagates that error. An
/// entropy error can occur after earlier callbacks have run; do not publish a
/// result that requires a complete decode until this returns `Ok(())`. As with
/// default decoding, some non-fatal JPEG anomalies are tolerated; in
/// particular success does not require an explicit EOI marker.
///
/// # Examples
///
/// ```
/// # let rgb = vec![128u8; 16 * 16 * 3];
/// # let jpeg = libjpeg_turbo_rs::compress(
/// #     &rgb,
/// #     16,
/// #     16,
/// #     libjpeg_turbo_rs::PixelFormat::Rgb,
/// #     90,
/// #     libjpeg_turbo_rs::Subsampling::S420,
/// # ).unwrap();
/// let mut row_count = 0usize;
/// libjpeg_turbo_rs::for_each_rgb_row(&jpeg, |row| {
///     assert_eq!(row.len(), 16 * 3);
///     row_count += 1;
///     Ok(())
/// })?;
/// assert_eq!(row_count, 16);
/// # Ok::<(), libjpeg_turbo_rs::JpegError>(())
/// ```
pub fn for_each_rgb_row(jpeg: &[u8], emit: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
    for_each_rgb_row_with_limits(jpeg, DecodeLimits::default(), emit)
}

/// Like [`for_each_rgb_row`], with caller-specified decoder limits.
///
/// The optional memory limit uses the existing conservative whole-frame
/// decoder estimate, checked before any row is emitted, rather than the strip
/// scratch size or the process's measured resident memory.
pub fn for_each_rgb_row_with_limits(
    jpeg: &[u8],
    limits: DecodeLimits,
    mut emit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    // Stop marker parsing at the first SOS: supported interleaved single-scan
    // streams stop there anyway, and unsupported progressive/multi-scan
    // streams are rejected immediately without walking later scans.
    let decoder: Decoder<'_> = Decoder::new_header_only(jpeg, limits)?;
    let frame: &FrameHeader = decoder.header();
    let samples = frame
        .components
        .iter()
        .map(|component| (component.horizontal_sampling, component.vertical_sampling));
    let is_420: bool = samples.clone().eq([(2, 2), (1, 1), (1, 1)]);
    let is_444: bool = !is_420 && samples.eq([(1, 1); 3]);
    let unsupported = || {
        JpegError::Unsupported(String::from(
            "RGB row decode requires 8-bit single-scan Huffman YCbCr 4:2:0 or 4:4:4",
        ))
    };
    if frame.precision != 8
        || frame.is_progressive
        || frame.is_lossless
        || decoder.is_arithmetic()
        || decoder.has_multiple_scans()
        || decoder.jpeg_color_space() != ColorSpace::YCbCr
        || (!is_420 && !is_444)
    {
        return Err(unsupported());
    }

    let geometry: RawGeometry = decoder.raw_strip_geometry()?;
    let mut state: RawStreamState<'_> = decoder
        .raw_stream_begin(&geometry)?
        .ok_or_else(unsupported)?;
    let mut current: Vec<Vec<u8>> = Decoder::raw_stream_scratch(&geometry)?;
    let width: usize = geometry.width;
    let rgb_row_bytes: usize = checked_span(&[width, 3], "packed RGB row")?;
    let mut rgb: Vec<u8> = try_zeroed_bytes(rgb_row_bytes, "packed RGB row")?;

    if !is_420 {
        for strip in 0..geometry.strip_count {
            decoder.raw_stream_strip(&mut state, &geometry, strip, &mut current)?;
            let rows: usize = geometry
                .strip_height
                .min(geometry.height - strip * geometry.strip_height);
            for y in 0..rows {
                let row = |comp_idx: usize| -> &[u8] {
                    let start: usize = y * geometry.components[comp_idx].padded_width;
                    &current[comp_idx][start..start + width]
                };
                decoder.ycbcr_to_rgb_row(row(0), row(1), row(2), &mut rgb, width);
                emit(&rgb)?;
            }
        }
        return Ok(());
    }

    let chroma_width: usize = geometry.components[1].width;
    let chroma_row_bytes: usize = checked_span(&[chroma_width, 2], "upsampled chroma row")?;

    if chroma_width <= 2 {
        // The standard decoder selects box replication for very narrow chroma,
        // which needs no cross-strip vertical neighbor.
        let mut chroma: [Vec<u8>; 2] = [
            try_zeroed_bytes(chroma_row_bytes, "upsampled chroma row")?,
            try_zeroed_bytes(chroma_row_bytes, "upsampled chroma row")?,
        ];
        for strip in 0..geometry.strip_count {
            decoder.raw_stream_strip(&mut state, &geometry, strip, &mut current)?;
            let rows: usize = geometry
                .strip_height
                .min(geometry.height - strip * geometry.strip_height);
            for y in 0..rows {
                let chroma_row: usize = y / 2;
                for chroma_idx in 0..2 {
                    let stride: usize = geometry.components[chroma_idx + 1].padded_width;
                    let src: &[u8] = &current[chroma_idx + 1]
                        [chroma_row * stride..chroma_row * stride + chroma_width];
                    for (out, &sample) in chroma[chroma_idx].chunks_exact_mut(2).zip(src) {
                        out.fill(sample);
                    }
                }
                let luma_start: usize = y * geometry.components[0].padded_width;
                decoder.ycbcr_to_rgb_row(
                    &current[0][luma_start..luma_start + width],
                    &chroma[0],
                    &chroma[1],
                    &mut rgb,
                    width,
                );
                emit(&rgb)?;
            }
        }
        return Ok(());
    }

    let upsampled_len: usize =
        HalfChromaRows::upsampled_len(&decoder, PixelFormat::Rgb, chroma_row_bytes)?;
    let mut upsampled: Vec<u8> = try_zeroed_bytes(upsampled_len, "upsampled chroma row")?;
    let mut converter: HalfChromaRows<'_> =
        HalfChromaRows::new(&decoder, PixelFormat::Rgb, chroma_width, &mut upsampled)?;

    // Keep at most two iMCU strips. Single-strip images need no lookahead;
    // multi-strip images decode the next strip lazily when the current strip's
    // last row needs its lower vertical interpolation neighbor.
    let mut ahead: Vec<Vec<u8>> = if geometry.strip_count > 1 {
        Decoder::raw_stream_scratch(&geometry)?
    } else {
        Vec::new()
    };
    let mut prior: [Vec<u8>; 2] = if geometry.strip_count > 1 {
        [
            try_zeroed_bytes(chroma_width, "previous chroma row")?,
            try_zeroed_bytes(chroma_width, "previous chroma row")?,
        ]
    } else {
        [Vec::new(), Vec::new()]
    };

    decoder.raw_stream_strip(&mut state, &geometry, 0, &mut current)?;
    for strip in 0..geometry.strip_count {
        let has_more: bool = strip + 1 < geometry.strip_count;
        let rows: usize = geometry
            .strip_height
            .min(geometry.height - strip * geometry.strip_height);
        let chroma_rows: usize = rows.div_ceil(2);
        for y in 0..rows {
            if has_more && y + 1 == rows {
                decoder.raw_stream_strip(&mut state, &geometry, strip + 1, &mut ahead)?;
            }
            let chroma_row: usize = y / 2;
            // The current row of a plane and its vertical neighbor.
            let filter_rows = |chroma_idx: usize| -> (&[u8], &[u8]) {
                let stride: usize = geometry.components[chroma_idx + 1].padded_width;
                let plane: &[u8] = &current[chroma_idx + 1];
                let current_row: &[u8] =
                    &plane[chroma_row * stride..chroma_row * stride + chroma_width];
                let neighbor: &[u8] = if y.is_multiple_of(2) {
                    if chroma_row > 0 {
                        &plane[(chroma_row - 1) * stride..(chroma_row - 1) * stride + chroma_width]
                    } else if strip == 0 {
                        current_row
                    } else {
                        &prior[chroma_idx]
                    }
                } else if chroma_row + 1 < chroma_rows {
                    &plane[(chroma_row + 1) * stride..(chroma_row + 1) * stride + chroma_width]
                } else if has_more {
                    &ahead[chroma_idx + 1][..chroma_width]
                } else {
                    current_row
                };
                (current_row, neighbor)
            };
            let (cb, cb_neighbor) = filter_rows(0);
            let (cr, cr_neighbor) = filter_rows(1);
            let luma_start: usize = y * geometry.components[0].padded_width;
            converter.convert(
                &decoder,
                &current[0][luma_start..luma_start + width],
                [cb, cr],
                Some([cb_neighbor, cr_neighbor]),
                &mut rgb,
                y,
            );
            emit(&rgb)?;
        }
        if has_more {
            for (chroma_idx, previous) in prior.iter_mut().enumerate() {
                let start: usize =
                    (chroma_rows - 1) * geometry.components[chroma_idx + 1].padded_width;
                previous.copy_from_slice(&current[chroma_idx + 1][start..start + chroma_width]);
            }
            core::mem::swap(&mut current, &mut ahead);
        }
    }
    Ok(())
}

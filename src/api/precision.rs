// libjpeg-turbo-rs: alloc prelude (no_std support, issue #356)
/// 12-bit and 16-bit sample precision support for JPEG encoding/decoding.
///
/// - 12-bit (J12SAMPLE / i16): DCT-based encode/decode with values 0-4095,
///   used in medical imaging (DICOM).
/// - 16-bit (J16SAMPLE / u16): lossless-only (SOF3) with values 0-65535.
use crate::common::error::{DecodeWarning, JpegError, Result};
use crate::common::types::{DecodeLimits, Subsampling};
use crate::decode::lossless;
use crate::decode::marker::MarkerReader;
use crate::encode::lossless::LosslessScan;
#[allow(unused_imports)]
use alloc::{format, vec};
#[allow(unused_imports)]
use alloc::{string::ToString, vec::Vec};

/// Decoded 12-bit JPEG image.
#[derive(Debug)]
pub struct Image12 {
    /// Pixel data as 12-bit samples (0-4095), interleaved
    /// `num_components` to a pixel, in the colour space
    /// [`decompress_12bit`] describes.
    pub data: Vec<i16>,
    pub width: usize,
    pub height: usize,
    pub num_components: usize,
}

/// Decoded 16-bit JPEG image.
#[derive(Debug)]
pub struct Image16 {
    /// Reconstructed samples. The nominal range is `0..=(2^precision - 1)`.
    /// Like libjpeg, the decoder casts to eight bits at precision 2–8
    /// and keeps 16 bits at higher precision. In malformed streams a
    /// sample can therefore exceed the nominal maximum.
    pub data: Vec<u16>,
    pub width: usize,
    pub height: usize,
    pub num_components: usize,
    /// Sample precision in bits (2-16). Default is 16 for backward compatibility.
    pub precision: u8,
}

// ============================================================
// 12-bit compress
// ============================================================

/// Compress 12-bit grayscale or RGB samples to an extended sequential JPEG.
pub fn compress_12bit(
    pixels: &[i16],
    width: usize,
    height: usize,
    num_components: usize,
    quality: u8,
    subsampling: Subsampling,
) -> Result<Vec<u8>> {
    compress_12bit_with_precision(
        pixels,
        width,
        height,
        num_components,
        quality,
        subsampling,
        None,
    )
}

/// Like [`compress_12bit`] with an explicit sample precision in the frame
/// header. Conversion and transform arithmetic still use 12-bit samples.
pub fn compress_12bit_with_precision(
    pixels: &[i16],
    width: usize,
    height: usize,
    num_components: usize,
    quality: u8,
    subsampling: Subsampling,
    precision_override: Option<u8>,
) -> Result<Vec<u8>> {
    let stride = crate::encode::precision12::row_length(width, height, num_components)?;
    let need = crate::common::layout::checked_span(&[stride, height], "12-bit samples")?;
    if pixels.len() < need {
        return Err(JpegError::BufferTooSmall {
            need,
            got: pixels.len(),
        });
    }
    crate::encode::precision12::packed(
        |y| &pixels[y * stride..(y + 1) * stride],
        width,
        height,
        num_components,
        quality,
        subsampling,
        precision_override.unwrap_or(12),
    )
}

// ============================================================
// 12-bit decompress
// ============================================================

/// Lossless reconstruction uses the interleaved output for history.
fn estimated_16bit_decode_bytes(width: usize, height: usize, components: usize) -> u64 {
    // SOF dimensions fit u16 and the frame has at most four components.
    width as u64 * height as u64 * components as u64 * core::mem::size_of::<u16>() as u64
}

/// Decompress a 12-bit JPEG (SOF1 extended sequential) to i16 samples.
///
/// Supports a single sequential Huffman scan. Progressive, multi-scan and
/// arithmetic streams return [`JpegError::Unsupported`].
///
/// Handles integral chroma subsampling ratios (4:4:4, 4:2:2, 4:2:0, etc.)
/// by decoding at component resolution and upsampling to full size.
///
/// The samples are in libjpeg's default output colour space for the source
/// (`jdapimin.c` `default_decompress_parms`): RGB for a YCbCr frame, CMYK
/// for a CMYK or YCCK frame, and the stored samples unchanged otherwise
/// (greyscale, an RGB-coded frame, an unrecognised component count).
///
/// Applies [`DecodeLimits::default`]; use [`decompress_12bit_with_limits`]
/// to bound the decode with a caller's budget.
pub fn decompress_12bit(data: &[u8]) -> Result<Image12> {
    decompress_12bit_with_limits(data, &DecodeLimits::default())
}

/// [`decompress_12bit`] under a caller's [`DecodeLimits`] (P4-199, #620).
///
/// `max_scans` bounds the header walk itself; `max_width`, `max_height` and
/// `max_pixels` are checked against the SOF before anything is sized from
/// it. `max_memory` covers the interleaved result, up to two padded iMCU rows
/// per component and one output-width row per expanded component. It is
/// checked before allocating these buffers (two bytes per sample). Exceeding any of them is
/// [`JpegError::LimitExceeded`].
///
/// A stream whose entropy-coded data ends before its last MCU is refused with
/// [`JpegError::UnexpectedEof`]; [`decompress_12bit_lenient`] decodes it as
/// djpeg does instead.
pub fn decompress_12bit_with_limits(data: &[u8], limits: &DecodeLimits) -> Result<Image12> {
    decompress_12bit_impl(data, limits, false, &mut Vec::new())
}

/// [`decompress_12bit`] that recovers from entropy-coded data ending before
/// the last MCU, as djpeg does (`JWRN_HIT_MARKER`): every MCU after the end,
/// up to the next restart marker, is mid-grey (2048), and the returned
/// warnings include [`DecodeWarning::TruncatedData`]. Other corruption is
/// still an error (P4-254).
pub fn decompress_12bit_lenient(data: &[u8]) -> Result<(Image12, Vec<DecodeWarning>)> {
    let mut warnings: Vec<DecodeWarning> = Vec::new();
    let image: Image12 =
        decompress_12bit_impl(data, &DecodeLimits::default(), true, &mut warnings)?;
    Ok((image, warnings))
}

/// The 12-bit decode behind [`decompress_12bit_with_limits`] and
/// [`decompress_12bit_lenient`]; `lenient` selects how a short entropy
/// segment is handled (P4-254).
pub(crate) fn decompress_12bit_impl(
    data: &[u8],
    limits: &DecodeLimits,
    lenient: bool,
    warnings: &mut Vec<DecodeWarning>,
) -> Result<Image12> {
    crate::decode::precision12::interleaved(data, limits, lenient, warnings)
}

// ============================================================
// 16-bit lossless compress
// ============================================================

/// Compress 16-bit sample data to lossless JPEG (SOF3).
pub fn compress_16bit(
    pixels: &[u16],
    width: usize,
    height: usize,
    num_components: usize,
    predictor: u8,
    point_transform: u8,
) -> Result<Vec<u8>> {
    compress_16bit_with_precision(
        pixels,
        width,
        height,
        num_components,
        predictor,
        point_transform,
        None,
    )
}

/// Like `compress_16bit` but with an explicit lossless precision override
/// (2..=16, the SOF3-legal range; the TurboJPEG layer uses 9..=12 for
/// 12-bit lossless and 13..=16 for 16-bit). When `None` the default of 16
/// is used.
pub fn compress_16bit_with_precision(
    pixels: &[u16],
    width: usize,
    height: usize,
    num_components: usize,
    predictor: u8,
    point_transform: u8,
    precision_override: Option<u8>,
) -> Result<Vec<u8>> {
    let (scan, expected) = wide_lossless_scan(
        width,
        height,
        num_components,
        predictor,
        point_transform,
        precision_override,
    )?;
    if pixels.len() < expected {
        return Err(JpegError::BufferTooSmall {
            need: expected,
            got: pixels.len(),
        });
    }
    let row_len = expected / height;
    scan.fixed(pixels[..expected].chunks_exact(row_len))
}

fn wide_lossless_scan(
    width: usize,
    height: usize,
    num_components: usize,
    predictor: u8,
    point_transform: u8,
    precision_override: Option<u8>,
) -> Result<(LosslessScan, usize)> {
    if !(1..=7).contains(&predictor) {
        return Err(JpegError::Unsupported(format!(
            "lossless predictor must be 1-7, got {}",
            predictor
        )));
    }
    if width == 0 || height == 0 {
        return Err(JpegError::CorruptData(
            "image dimensions must be non-zero".to_string(),
        ));
    }
    if num_components != 1 && num_components != 3 {
        return Err(JpegError::Unsupported(format!(
            "16-bit supports 1 or 3 components, got {}",
            num_components
        )));
    }
    let precision: u8 = precision_override.unwrap_or(16);
    // SOF3-legal precision range (2..=16, same contract as
    // compress_lossless_arbitrary); enforcing precision <= 16 also implies
    // pt <= 15, keeping Al inside its 4-bit SOS field (codex review on
    // issue #382: with the old `pt > 15` guard removed, Some(17)/Pt=16
    // would serialize a self-inconsistent Al and Some(255)/Pt=32 would
    // panic in the residual shifts). The TurboJPEG capi layer routes
    // 9..=12 (tj3Compress12 lossless) and 13..=16 (tj3Compress16) here.
    if !(2..=16).contains(&precision) {
        return Err(JpegError::Unsupported(format!(
            "lossless precision override must be 2-16, got {}",
            precision
        )));
    }
    // Same contract as decode: 0 <= Pt <= precision - 1 (jdlossls.c:247-261;
    // the encoder writes Al into the SOS, and C refuses to decode Al >=
    // precision). The old `> 15` guard let pt >= precision slip through for
    // sub-16 precision overrides, making `1 << (precision - pt - 1)`
    // negative in lossless prediction (issue #382). Parameter checks run
    // before buffer sizing so absurd dimensions cannot panic the error
    // path first, and the sizing itself is checked.
    if point_transform >= precision {
        return Err(JpegError::Unsupported(format!(
            "point transform must be 0..{} (< precision {}), got {}",
            precision - 1,
            precision,
            point_transform
        )));
    }
    let scan = LosslessScan {
        width,
        height,
        components: num_components,
        precision,
        predictor,
        point_transform,
        restart_interval: 0,
    };
    let expected = scan.sample_count()?;
    Ok((scan, expected))
}

// ============================================================
// 16-bit lossless decompress
// ============================================================

/// Decompress lossless JPEG to 16-bit sample data.
///
/// Applies [`DecodeLimits::default`]; use [`decompress_16bit_with_limits`]
/// to bound the decode with a caller's budget.
pub fn decompress_16bit(data: &[u8]) -> Result<Image16> {
    decompress_16bit_with_limits(data, &DecodeLimits::default())
}

/// [`decompress_16bit`] under a caller's [`DecodeLimits`] (P4-199, #620).
///
/// Same checks, in the same order, as [`decompress_12bit_with_limits`];
/// `max_memory` is checked against the interleaved `u16` output.
/// Differences and predictions share that storage.
pub fn decompress_16bit_with_limits(data: &[u8], limits: &DecodeLimits) -> Result<Image16> {
    let mut reader = MarkerReader::new(data);
    reader.set_scan_cap(limits.max_scans);
    let metadata = reader.read_markers()?;
    // Frame-dimension guard (issue #355 review HIGH-1): bounds the header
    // bomb before block buffers are sized from the SOF.
    limits.check_frame(
        metadata.frame.width as usize,
        metadata.frame.height as usize,
    )?;
    limits.check_scans(metadata.scans.len())?;

    let frame = &metadata.frame;
    if frame.precision != 16 {
        return Err(JpegError::Unsupported(format!(
            "decompress_16bit requires precision=16, got {}",
            frame.precision
        )));
    }
    if !frame.is_lossless {
        return Err(JpegError::Unsupported(
            "16-bit requires lossless JPEG".to_string(),
        ));
    }
    decode_lossless_samples(data, &metadata, Some(limits), false, &mut Vec::new())
}

fn decode_lossless_samples(
    data: &[u8],
    metadata: &crate::decode::marker::JpegMetadata,
    limits: Option<&DecodeLimits>,
    lenient: bool,
    warnings: &mut Vec<DecodeWarning>,
) -> Result<Image16> {
    let frame = &metadata.frame;
    let width = usize::from(frame.width);
    let height = usize::from(frame.height);
    let components = frame.components.len();
    let precision = frame.precision;
    let predictor = metadata.scan.spec_start;
    let pt = metadata.scan.succ_low;
    if !(1..=7).contains(&predictor) {
        return Err(JpegError::Unsupported(format!(
            "lossless predictor {predictor} (must be 1-7)"
        )));
    }
    if pt >= precision {
        return Err(JpegError::CorruptData(format!(
            "lossless point transform Al={pt} must be < precision {precision}"
        )));
    }
    let mut rows = lossless::HuffmanRows::new(data, metadata)?;
    if let Some(limits) = limits {
        limits.check_memory(estimated_16bit_decode_bytes(width, height, components))?;
    }
    let samples =
        crate::common::layout::checked_span(&[width, height, components], "lossless samples")?;
    let mut output = crate::common::try_alloc::try_filled_vec(samples, 0u16, "lossless samples")?;
    let stride = width * components;
    for y in 0..height {
        let (done, rest) = output.split_at_mut(y * stride);
        let previous = (y != 0).then(|| &done[done.len() - stride..]);
        rows.read_row(y, &mut rest[..stride], previous, lenient, warnings)?;
    }
    // Point-transform and cast only after all predictions. JSAMPLE is
    // eight bits. Both J12SAMPLE and J16SAMPLE preserve all 16 bits.
    if pt != 0 || precision <= 8 {
        let mask = if precision <= 8 {
            u8::MAX as u16
        } else {
            u16::MAX
        };
        for sample in &mut output {
            *sample = (*sample << pt) & mask;
        }
    }
    Ok(Image16 {
        data: output,
        width,
        height,
        num_components: components,
        precision,
    })
}

// ============================================================
// 12-bit scanline wrappers
// ============================================================

/// Write 12-bit scanlines (i16 samples, 0-4095) to a JPEG byte stream.
///
/// Reads the first `width * num_components` samples from each row. Any
/// padding at the end of an individual row is ignored.
pub fn write_scanlines_12(
    rows: &[&[i16]],
    width: usize,
    height: usize,
    num_components: usize,
    quality: u8,
    subsampling: Subsampling,
) -> Result<Vec<u8>> {
    if rows.len() != height {
        return Err(JpegError::Unsupported(format!(
            "expected {} rows, got {}",
            height,
            rows.len()
        )));
    }
    let need = crate::encode::precision12::row_length(width, height, num_components)?;
    for row in rows {
        if row.len() < need {
            return Err(JpegError::BufferTooSmall {
                need,
                got: row.len(),
            });
        }
    }
    crate::encode::precision12::packed(
        |y| rows[y],
        width,
        height,
        num_components,
        quality,
        subsampling,
        12,
    )
}

/// Read 12-bit scanlines from a JPEG byte stream.
///
/// Returns up to `num_lines` rows, starting at the top. The entire scan is
/// validated, but the decoder converts and stores only the requested rows.
pub fn read_scanlines_12(data: &[u8], num_lines: usize) -> Result<Vec<Vec<i16>>> {
    crate::decode::precision12::scanlines(data, num_lines)
}

fn copy_scanlines<T: Copy>(samples: &[T], stride: usize, count: usize) -> Result<Vec<Vec<T>>> {
    let count = count.min(samples.len() / stride);
    let mut rows = crate::common::try_alloc::try_with_capacity(count, "high-precision scanlines")?;
    for row in samples.chunks_exact(stride).take(count) {
        let mut copy =
            crate::common::try_alloc::try_with_capacity(stride, "high-precision scanline")?;
        copy.extend_from_slice(row);
        rows.push(copy);
    }
    Ok(rows)
}

// ============================================================
// 16-bit scanline wrappers
// ============================================================

/// Write 16-bit scanlines (u16 samples, 0-65535) to a lossless JPEG byte stream.
///
/// Uses the SOF3 writer of `compress_16bit` directly on the row slices.
/// Each row must contain at least `width * num_components` samples.
/// Any trailing padding in a row is ignored.
pub fn write_scanlines_16(
    rows: &[&[u16]],
    width: usize,
    height: usize,
    num_components: usize,
    predictor: u8,
    point_transform: u8,
) -> Result<Vec<u8>> {
    if rows.len() != height {
        return Err(JpegError::Unsupported(format!(
            "expected {} rows, got {}",
            height,
            rows.len()
        )));
    }
    let (scan, expected) = wide_lossless_scan(
        width,
        height,
        num_components,
        predictor,
        point_transform,
        None,
    )?;
    let row_len = expected / height;
    for row in rows.iter() {
        if row.len() < row_len {
            return Err(JpegError::BufferTooSmall {
                need: row_len,
                got: row.len(),
            });
        }
    }
    scan.fixed(rows.iter().map(|row| &row[..row_len]))
}

/// Read 16-bit scanlines from a lossless JPEG byte stream.
///
/// Decompresses the full image via `decompress_16bit`, then splits the result
/// into per-row vectors of `u16` samples.
pub fn read_scanlines_16(data: &[u8], num_lines: usize) -> Result<Vec<Vec<u16>>> {
    let image: Image16 = decompress_16bit(data)?;
    copy_scanlines(&image.data, image.width * image.num_components, num_lines)
}

// ============================================================
// Arbitrary-precision lossless compress (2-16 bit)
// ============================================================

/// Compress lossless JPEG with arbitrary precision (2-16 bit).
///
/// Pixel values must be in range `0..=(2^precision - 1)`.
/// For precisions <= 8, values fit in `u8` but we accept `u16` for API uniformity.
pub fn compress_lossless_arbitrary(
    pixels: &[u16],
    width: usize,
    height: usize,
    num_components: usize,
    precision: u8,
    predictor: u8,
    point_transform: u8,
) -> Result<Vec<u8>> {
    if !(2..=16).contains(&precision) {
        return Err(JpegError::Unsupported(format!(
            "lossless precision must be 2-16, got {}",
            precision
        )));
    }
    if !(1..=7).contains(&predictor) {
        return Err(JpegError::Unsupported(format!(
            "lossless predictor must be 1-7, got {}",
            predictor
        )));
    }
    if point_transform >= precision {
        return Err(JpegError::Unsupported(format!(
            "point transform must be 0..{} (< precision {}), got {}",
            precision - 1,
            precision,
            point_transform
        )));
    }
    if width == 0 || height == 0 {
        return Err(JpegError::CorruptData(
            "image dimensions must be non-zero".to_string(),
        ));
    }
    if num_components != 1 && num_components != 3 {
        return Err(JpegError::Unsupported(format!(
            "lossless supports 1 or 3 components, got {}",
            num_components
        )));
    }
    let scan = LosslessScan {
        width,
        height,
        components: num_components,
        precision,
        predictor,
        point_transform,
        restart_interval: 0,
    };
    let expected = scan.sample_count()?;
    if pixels.len() < expected {
        return Err(JpegError::BufferTooSmall {
            need: expected,
            got: pixels.len(),
        });
    }
    // Validate that all pixel values are within the precision range
    let max_val: u16 = ((1u32 << precision as u32) - 1) as u16;
    for (idx, &val) in pixels[..expected].iter().enumerate() {
        if val > max_val {
            return Err(JpegError::Unsupported(format!(
                "pixel[{}] value {} exceeds max {} for {}-bit precision",
                idx, val, max_val, precision
            )));
        }
    }
    scan.optimized(&pixels[..expected])
}

// ============================================================
// Arbitrary-precision lossless decompress (2-16 bit)
// ============================================================

/// Decompress lossless JPEG with arbitrary precision (2-16 bit).
///
/// Reads the precision from the SOF3 marker and returns an `Image16`
/// with the `precision` field set accordingly.
///
/// A stream whose entropy-coded data ends before its last row is refused
/// with [`JpegError::UnexpectedEof`]; [`decompress_lossless_arbitrary_lenient`]
/// decodes it as djpeg does instead.
pub fn decompress_lossless_arbitrary(data: &[u8]) -> Result<Image16> {
    decompress_lossless_arbitrary_impl(data, false, &mut Vec::new())
}

/// [`decompress_lossless_arbitrary`] that recovers from entropy-coded data
/// ending before the last row, as djpeg does (`JWRN_HIT_MARKER`): every row
/// after the end, up to the next restart marker, is mid-grey
/// (`1 << (precision - 1)`), and the returned warnings include
/// [`DecodeWarning::TruncatedData`]. Other corruption is still an error
/// (P4-254).
pub fn decompress_lossless_arbitrary_lenient(data: &[u8]) -> Result<(Image16, Vec<DecodeWarning>)> {
    let mut warnings: Vec<DecodeWarning> = Vec::new();
    let image: Image16 = decompress_lossless_arbitrary_impl(data, true, &mut warnings)?;
    Ok((image, warnings))
}

fn decompress_lossless_arbitrary_impl(
    data: &[u8],
    lenient: bool,
    warnings: &mut Vec<DecodeWarning>,
) -> Result<Image16> {
    let mut reader = MarkerReader::new(data);
    let metadata = reader.read_markers()?;
    // Default frame-dimension guard (issue #355 review HIGH-1): this
    // entry point has no limits API, so the permissive defaults bound
    // the header bomb before block buffers are sized from the SOF.
    crate::common::types::DecodeLimits::default().check_frame(
        metadata.frame.width as usize,
        metadata.frame.height as usize,
    )?;

    let frame = &metadata.frame;
    let precision = frame.precision;
    if !(2..=16).contains(&precision) {
        return Err(JpegError::Unsupported(format!(
            "lossless precision must be 2-16, got {}",
            precision
        )));
    }
    if !frame.is_lossless {
        return Err(JpegError::Unsupported(
            "decompress_lossless_arbitrary requires lossless JPEG (SOF3)".to_string(),
        ));
    }
    decode_lossless_samples(data, &metadata, None, lenient, warnings)
}

#[cfg(test)]
mod tests {
    use super::decompress_12bit;

    #[test]
    fn unsupported_12bit_sampling_layout_returns_error_instead_of_panicking() {
        // Minimized from Fuzz Smoke run 117. Runs 118 and 121 reached the
        // same out-of-bounds write with independently generated inputs.
        let data: &[u8] = &[
            0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x45, 0xff, 0xf9, 0x01, 0x00,
            0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x03, 0x02, 0x02,
            0x03, 0x02, 0x02, 0x03, 0x03, 0x03, 0x03, 0x04, 0x03, 0x23, 0x04, 0x05, 0x08, 0x05,
            0x05, 0x04, 0x04, 0x05, 0x0a, 0x07, 0x07, 0x06, 0x08, 0x0c, 0x0a, 0x0c, 0x0c, 0x0b,
            0x0a, 0x0b, 0x0b, 0x0d, 0x0e, 0x12, 0x10, 0x0d, 0x0e, 0x11, 0x0e, 0x0b, 0x0b, 0x10,
            0x16, 0x10, 0x11, 0x13, 0x14, 0x15, 0x15, 0x15, 0x0c, 0x0f, 0x17, 0x18, 0x16, 0x14,
            0x18, 0x12, 0x14, 0x15, 0x14, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x0b, 0x04, 0x04, 0x05,
            0x04, 0x05, 0x09, 0x05, 0x05, 0x09, 0x14, 0x0d, 0x0b, 0x0d, 0x14, 0x14, 0x14, 0x14,
            0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14,
            0x14, 0x3b, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14, 0x14,
            0x14, 0x14, 0x14, 0x14, 0x14, 0xff, 0xec, 0x14, 0x14, 0x14, 0x14, 0xff, 0xd9, 0x14,
            0x14, 0x14, 0x14, 0x14, 0xff, 0xc0, 0x00, 0x11, 0x0c, 0x00, 0x40, 0x00, 0x40, 0x03,
            0x01, 0x22, 0x00, 0x02, 0x31, 0x01, 0x03, 0x11, 0x01, 0xff, 0xc4, 0x00, 0x1f, 0x00,
            0x00, 0x01, 0x05, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b,
            0xff, 0xc4, 0x00, 0xb5, 0x10, 0x00, 0x02, 0x01, 0x03, 0x03, 0x02, 0x04, 0x03, 0x05,
            0x05, 0x04, 0x04, 0x00, 0x00, 0x01, 0x7d, 0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0xff,
            0xdc, 0x21, 0x33, 0x41, 0x06, 0x13, 0x51, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
            0x2f, 0xa1, 0x08, 0x23, 0x60, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62,
            0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x16,
            0x14, 0x18, 0x12, 0x14, 0x15, 0x14, 0xff, 0xca, 0x00, 0x0b, 0x08, 0x00, 0x10, 0x00,
            0x10, 0x01, 0x01, 0x11, 0x00, 0xff, 0xcc, 0x00, 0x04, 0x00, 0x10, 0xff, 0xda, 0x00,
            0x08, 0x01, 0x01, 0x00, 0x00, 0x00, 0x01, 0xc1, 0xff, 0xcc, 0x00, 0x04, 0x10, 0x05,
            0xff, 0xda, 0x00, 0x0c, 0x01, 0x01, 0x00, 0x01, 0x05, 0x02, 0x5a, 0xa4, 0x3e, 0x6c,
            0xa6, 0x13, 0xbc, 0xff, 0xcc, 0x00, 0x04, 0x10, 0x05, 0xff, 0xda, 0x00, 0x08, 0x01,
            0x01, 0x00, 0x26, 0x3f, 0x02, 0x50, 0xde, 0xde, 0xf3, 0x26, 0x96, 0x67, 0xb5, 0x4a,
            0x5f, 0xb7, 0x36, 0x9c, 0x6b, 0xdb, 0xe5, 0xfa, 0x65, 0x99, 0x08, 0x4a, 0x8f, 0xbd,
            0xcf, 0x87, 0xa5, 0x23, 0x2b, 0x73, 0x2d, 0xac, 0x7c, 0xff, 0xcc, 0x00, 0x04, 0x10,
            0x05, 0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x01, 0x3f, 0x21, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0x0a, 0x1b, 0xfe, 0xa6, 0x4f, 0xfc, 0x91, 0xff,
            0x00, 0xe5, 0x88, 0x18, 0x1d, 0x72, 0x33, 0x72, 0x18, 0x29, 0xc7, 0x3f, 0xca, 0x31,
            0x01, 0x68, 0x74, 0x00, 0x9d, 0x55, 0x33, 0x00, 0x00, 0x2c, 0xbb, 0xe3, 0x6a, 0xab,
            0x01, 0xff, 0xd9, 0x9e, 0xdf, 0x9f, 0x5d, 0xb7, 0x52, 0xe5, 0x92, 0x49, 0x92, 0x4c,
            0xab, 0x63, 0x0b, 0x1f, 0x18, 0x5c, 0x0d, 0xcc, 0x4b, 0x15, 0xc0, 0xc9, 0xee, 0x4f,
            0x1d, 0xce, 0x90, 0xb2, 0x48, 0x19, 0x16, 0x72, 0x20, 0xf2, 0x83, 0x34, 0x68, 0x79,
        ];

        assert!(decompress_12bit(data).is_err());
    }
}

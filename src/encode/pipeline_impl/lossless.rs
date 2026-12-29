use super::{format, ImageLayout, JpegError, PixelFormat, Result, ToString, Vec};
use crate::encode::lossless::LosslessScan;

/// Compress as lossless JPEG (SOF3).
///
/// Uses predictor 1 (left) and no point transform.
/// Produces exact pixel-identical output when decoded.
/// Supports grayscale and interleaved RGB.
pub fn compress_lossless(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
) -> Result<Vec<u8>> {
    compress_lossless_extended(pixels, width, height, pixel_format, 1, 0, 0)
}

/// Compress as lossless JPEG (SOF3) with configurable predictor and point transform.
///
/// # Arguments
/// * `predictor` - Predictor selection value (1-7), as defined in ITU-T T.81 Table H.1
/// * `point_transform` - Point transform value (0-7), right-shifts pixel data before encoding
///
/// Supports grayscale (1-component) and RGB (3-component interleaved).
/// RGB samples are encoded directly with an Adobe APP14 marker.
pub fn compress_lossless_extended(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    predictor: u8,
    point_transform: u8,
    restart_interval: u16,
) -> Result<Vec<u8>> {
    compress_lossless_extended_precision(
        pixels,
        width,
        height,
        pixel_format,
        predictor,
        point_transform,
        restart_interval,
        8,
    )
}

/// Like `compress_lossless_extended` but with an explicit sample precision
/// (2..=8). The precision field controls the SOF3 marker and the lossless
/// predictor arithmetic; the source samples are still `u8` (8-bit values).
#[allow(clippy::too_many_arguments)]
pub fn compress_lossless_extended_precision(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    predictor: u8,
    point_transform: u8,
    restart_interval: u16,
    precision: u8,
) -> Result<Vec<u8>> {
    if !(1..=7).contains(&predictor) {
        return Err(JpegError::Unsupported(format!(
            "lossless predictor must be 1-7, got {}",
            predictor
        )));
    }

    if !(2..=8).contains(&precision) {
        return Err(JpegError::Unsupported(format!(
            "lossless precision must be 2-8 for 8-bit samples, got {}",
            precision
        )));
    }

    if point_transform >= precision {
        return Err(JpegError::Unsupported(format!(
            "point transform must be 0-{} for {}-bit precision, got {}",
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
    if width > 65535 || height > 65535 {
        return Err(JpegError::CorruptData(format!(
            "JPEG dimensions must be <= 65535, got {}x{}",
            width, height
        )));
    }
    // T.81 H.1.1: a lossless restart interval is a whole number of MCU rows,
    // and an MCU here is one pixel. C refuses any other at compress time
    // (`jclossls.c` start_pass, `JERR_BAD_RESTART`), and decoders, this
    // crate's included, refuse the stream it would make.
    if restart_interval > 0 && !usize::from(restart_interval).is_multiple_of(width) {
        // C's `JERR_BAD_RESTART` text (`jerror.h`), verbatim.
        return Err(JpegError::Unsupported(format!(
            "Invalid restart interval {}; must be an integer multiple of the \
             number of MCUs in an MCU row ({})",
            restart_interval, width
        )));
    }

    let bpp: usize = pixel_format.bytes_per_pixel();
    let expected_size: usize =
        ImageLayout::packed(width, height, bpp, "lossless encode input")?.total_bytes();
    if pixels.len() < expected_size {
        return Err(JpegError::BufferTooSmall {
            need: expected_size,
            got: pixels.len(),
        });
    }

    if !matches!(pixel_format, PixelFormat::Grayscale | PixelFormat::Rgb) {
        return Err(JpegError::Unsupported(format!(
            "lossless encoding does not support {:?}, use Grayscale or Rgb",
            pixel_format
        )));
    }
    LosslessScan {
        width,
        height,
        components: bpp,
        predictor,
        point_transform,
        precision,
        restart_interval,
    }
    .optimized(&pixels[..expected_size])
}

/// Compress as lossless JPEG with arithmetic entropy coding (SOF11).
///
/// Same predictor-based pipeline as SOF3 but uses ArithEncoder instead of
/// Huffman coding. Writes SOF11 (0xCB) marker and DAC conditioning parameters.
pub fn compress_lossless_arithmetic(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    predictor: u8,
    point_transform: u8,
) -> Result<Vec<u8>> {
    if !(1..=7).contains(&predictor) {
        return Err(JpegError::Unsupported(format!(
            "lossless predictor must be 1-7, got {}",
            predictor
        )));
    }

    if point_transform >= 8 {
        return Err(JpegError::Unsupported(format!(
            "point transform must be 0-7 for 8-bit precision, got {}",
            point_transform
        )));
    }

    if width == 0 || height == 0 {
        return Err(JpegError::CorruptData(
            "image dimensions must be non-zero".to_string(),
        ));
    }
    if width > 65535 || height > 65535 {
        return Err(JpegError::CorruptData(format!(
            "JPEG dimensions must be <= 65535, got {}x{}",
            width, height
        )));
    }

    let bpp: usize = pixel_format.bytes_per_pixel();
    let expected_size: usize =
        ImageLayout::packed(width, height, bpp, "lossless encode input")?.total_bytes();
    if pixels.len() < expected_size {
        return Err(JpegError::BufferTooSmall {
            need: expected_size,
            got: pixels.len(),
        });
    }

    if !matches!(pixel_format, PixelFormat::Grayscale | PixelFormat::Rgb) {
        return Err(JpegError::Unsupported(format!(
            "lossless arithmetic encoding does not support {:?}, use Grayscale or Rgb",
            pixel_format
        )));
    }
    LosslessScan {
        width,
        height,
        components: bpp,
        predictor,
        point_transform,
        precision: 8,
        restart_interval: 0,
    }
    .arithmetic(&pixels[..expected_size])
}

// libjpeg-turbo-rs: alloc prelude (no_std support, issue #356)
/// YUV planar encode/decode API.
///
/// The Rust counterparts of TurboJPEG's YUV functions (`docs/C_API_REFERENCE.md`
/// maps each C call; the packed forms take no `align` and are not drop-in
/// replacements for every packed C call):
///
/// - `encode_yuv` / `encode_yuv_planes` — RGB → YUV color conversion (no JPEG)
/// - `compress_from_yuv` / `compress_from_yuv_planes` — YUV → JPEG compression
/// - `decompress_to_yuv` / `decompress_to_yuv_planes` — JPEG → YUV decompression
/// - `decode_yuv` / `decode_yuv_planes` — YUV → RGB color conversion (no JPEG)
///
/// Packed YUV format: Y plane concatenated with Cb plane then Cr plane.
/// For grayscale, only the Y plane is present.
use crate::api::raw_data::{compress_raw, decompress_raw};
use crate::api::raw_strips::{RawGeometry, RawStripReader};
use crate::common::bufsize::{yuv_plane_height, yuv_plane_size, yuv_plane_width};
use crate::common::error::{DecodeWarning, JpegError, Result};
use crate::common::layout::{checked_span, ImageLayout};
use crate::common::try_alloc::try_zeroed_bytes;
use crate::common::types::{PixelFormat, Subsampling};
use crate::decode::pipeline::Decoder;
use crate::encode::color as encode_color;
use crate::encode::pipeline::select_color_row;
#[allow(unused_imports)]
use alloc::{format, vec};
#[allow(unused_imports)]
use alloc::{string::ToString, vec::Vec};

/// Extract R, G, B channel offsets and bytes-per-pixel for the given pixel format.
/// Returns `None` for formats that do not support direct RGB extraction (Grayscale, Cmyk, Rgb565).
fn rgb_offsets(pixel_format: PixelFormat) -> Option<(usize, usize, usize, usize)> {
    let r_off: usize = pixel_format.red_offset()?;
    let g_off: usize = pixel_format.green_offset()?;
    let b_off: usize = pixel_format.blue_offset()?;
    let bpp: usize = pixel_format.bytes_per_pixel();
    Some((r_off, g_off, b_off, bpp))
}

/// The three packed-plane sizes as one span, refusing a total that is not
/// representable.
///
/// Each plane individually fits `isize::MAX` — `yuv_plane_size` proves that —
/// but their sum need not, and callers use the total as the bound on a
/// caller-supplied buffer, where a wrapped value compares too low
/// (P4-139 chunk 2).
fn checked_sum_of_planes(y: usize, cb: usize, cr: usize) -> Result<usize> {
    let total: Option<usize> = y
        .checked_add(cb)
        .and_then(|partial| partial.checked_add(cr))
        .filter(|sum| *sum <= isize::MAX as usize);
    total.ok_or(JpegError::LimitExceeded {
        what: "packed YUV buffer",
        actual: u64::MAX,
        limit: isize::MAX as u64,
    })
}

/// Validate that a pixel buffer has the expected size.
///
/// Both `encode_yuv_planes` and `encode_yuv` call this before allocating
/// their output. The product has to be
/// the checked one: `width * height * bpp` unchecked wraps, and a wrapped
/// expectation compares *below* the caller's length — `(1 << 62) x 4` at three
/// bytes per pixel wraps to exactly 0, so an **empty** buffer passed the check
/// that exists to reject it and the row loops then indexed it
/// (P4-139 chunk 2).
fn validate_pixel_buffer(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
) -> Result<()> {
    let bpp: usize = pixel_format.bytes_per_pixel();
    let expected: usize =
        ImageLayout::packed(width, height, bpp, "YUV source image")?.total_bytes();
    if pixels.len() < expected {
        return Err(JpegError::BufferTooSmall {
            need: expected,
            got: pixels.len(),
        });
    }
    Ok(())
}

// ──────────────────────────────────────────────
// RGB → YUV (color conversion only, no JPEG)
// ──────────────────────────────────────────────

/// Convert RGB pixels to packed YUV buffer with chroma subsampling.
///
/// The packed format concatenates the Y plane, then Cb, then Cr.
/// For grayscale input, only the Y plane is produced.
///
/// Uses BT.601 coefficients matching libjpeg-turbo's color conversion.
pub fn encode_yuv(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    subsampling: Subsampling,
) -> Result<Vec<u8>> {
    let layout = YuvLayout::from_pixels(pixels, width, height, pixel_format, subsampling)?;
    let has_chroma = pixel_format != PixelFormat::Grayscale;
    let size = if has_chroma {
        layout.packed_len()?
    } else {
        layout.y_len
    };
    let mut packed = try_zeroed_bytes(size, "packed YUV buffer")?;
    let (y, chroma) = packed.split_at_mut(layout.y_len);
    layout.encode(
        pixels,
        pixel_format,
        y,
        has_chroma.then(|| chroma.split_at_mut(layout.c_len)),
    )?;
    Ok(packed)
}

/// Convert RGB pixels to separate Y/Cb/Cr plane buffers.
///
/// Returns 1 plane (Y only) for grayscale, or 3 planes (Y, Cb, Cr) for color.
/// Chroma planes are downsampled according to the subsampling mode.
pub fn encode_yuv_planes(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    subsampling: Subsampling,
) -> Result<Vec<Vec<u8>>> {
    let layout = YuvLayout::from_pixels(pixels, width, height, pixel_format, subsampling)?;
    let mut y = try_zeroed_bytes(layout.y_len, "Y plane")?;
    if pixel_format == PixelFormat::Grayscale {
        layout.encode(pixels, pixel_format, &mut y, None)?;
        return Ok(vec![y]);
    }
    let mut cb = try_zeroed_bytes(layout.c_len, "Cb plane")?;
    let mut cr = try_zeroed_bytes(layout.c_len, "Cr plane")?;
    layout.encode(pixels, pixel_format, &mut y, Some((&mut cb, &mut cr)))?;
    Ok(vec![y, cb, cr])
}

// The luma dimensions are rounded up to whole chroma groups. Check their
// product once, before allocating or indexing either representation.
struct YuvLayout {
    width: usize,
    height: usize,
    y_stride: usize,
    y_len: usize,
    c_stride: usize,
    c_len: usize,
    horizontal: usize,
    vertical: usize,
}

impl YuvLayout {
    fn new(width: usize, height: usize, subsampling: Subsampling) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(JpegError::CorruptData(
                "image dimensions must be non-zero".to_string(),
            ));
        }
        let y_stride = yuv_plane_width(0, width, subsampling);
        let y_height = yuv_plane_height(0, height, subsampling);
        if y_stride == 0 || y_height == 0 {
            return Err(JpegError::LimitExceeded {
                what: "padded Y plane",
                actual: u64::MAX,
                limit: isize::MAX as u64,
            });
        }
        let y_len = checked_span(&[y_stride, y_height], "padded Y plane")?;
        let horizontal = subsampling.mcu_width_blocks();
        let vertical = subsampling.mcu_height_blocks();
        Ok(Self {
            width,
            height,
            y_stride,
            y_len,
            c_stride: y_stride / horizontal,
            c_len: y_len / (horizontal * vertical),
            horizontal,
            vertical,
        })
    }

    fn packed_len(&self) -> Result<usize> {
        checked_sum_of_planes(self.y_len, self.c_len, self.c_len)
    }

    fn from_pixels(
        pixels: &[u8],
        width: usize,
        height: usize,
        format: PixelFormat,
        subsampling: Subsampling,
    ) -> Result<Self> {
        validate_pixel_buffer(pixels, width, height, format)?;
        Self::new(width, height, subsampling)
    }

    fn encode(
        &self,
        pixels: &[u8],
        format: PixelFormat,
        y: &mut [u8],
        chroma: Option<(&mut [u8], &mut [u8])>,
    ) -> Result<()> {
        let width = self.width;
        let stride = self.y_stride;
        let Some((cb, cr)) = chroma else {
            for (src, dst) in pixels
                .chunks_exact(width)
                .take(self.height)
                .zip(y.chunks_exact_mut(stride))
            {
                dst[..width].copy_from_slice(src);
                dst[width..].fill(src[width - 1]);
            }
            extend_bottom(y, stride, self.height);
            return Ok(());
        };

        let (red, green, blue, bpp) = rgb_offsets(format).ok_or_else(|| {
            JpegError::CorruptData(format!(
                "pixel format {format:?} is not supported for YUV encoding"
            ))
        })?;
        // An alpha-first row, viewed one byte later, is an alpha-last
        // row up to the final pixel. The next pixel's alpha is the ignored
        // fourth byte. Leave the final pixel to the scalar converter so no
        // read extends beyond the source row.
        let (row_format, shift) = match format {
            PixelFormat::Rgbx => (PixelFormat::Rgba, 0),
            PixelFormat::Bgrx => (PixelFormat::Bgra, 0),
            PixelFormat::Argb | PixelFormat::Xrgb => (PixelFormat::Rgba, 1),
            PixelFormat::Abgr | PixelFormat::Xbgr => (PixelFormat::Bgra, 1),
            _ => (format, 0),
        };
        let kernel = if crate::simd::scalar_requested() {
            None
        } else {
            select_color_row(row_format, &crate::simd::detect_encoder_native())
        };
        let convert = |row: usize, y: &mut [u8], cb: &mut [u8], cr: &mut [u8]| {
            let src = &pixels[row * width * bpp..(row + 1) * width * bpp];
            let mut done = 0;
            if let Some(kernel) = kernel {
                done = width - shift;
                if done > 0 {
                    kernel(
                        &src[shift..shift + done * bpp],
                        &mut y[..done],
                        &mut cb[..done],
                        &mut cr[..done],
                        done,
                    );
                }
            }
            if done < width {
                encode_color::generic_to_ycbcr_row(
                    &src[done * bpp..],
                    &mut y[done..],
                    &mut cb[done..],
                    &mut cr[done..],
                    width - done,
                    bpp,
                    red,
                    green,
                    blue,
                );
            }
        };

        if self.horizontal == 1 && self.vertical == 1 {
            for (row, ((y, cb), cr)) in y
                .chunks_exact_mut(width)
                .zip(cb.chunks_exact_mut(width))
                .zip(cr.chunks_exact_mut(width))
                .enumerate()
            {
                convert(row, y, cb, cr);
            }
            return Ok(());
        }

        // Only the chroma for one row group needs to survive conversion.
        // Its span is bounded by y_len, including for a one-row image.
        let group_len = stride * self.vertical;
        let mut blue_rows = try_zeroed_bytes(group_len, "Cb rows")?;
        let mut red_rows = try_zeroed_bytes(group_len, "Cr rows")?;
        let reduce = match (self.horizontal, self.vertical) {
            (2, 1) => reduce_chroma::<2, 1>,
            (2, 2) => reduce_chroma::<2, 2>,
            (1, 2) => reduce_chroma::<1, 2>,
            (4, 1) => reduce_chroma::<4, 1>,
            (1, 4) => reduce_chroma::<1, 4>,
            (4, 2) => reduce_chroma::<4, 2>,
            (2, 4) => reduce_chroma::<2, 4>,
            _ => unreachable!("all subsampling factors covered"),
        };
        for (group, ((y_rows, cb), cr)) in y
            .chunks_exact_mut(group_len)
            .zip(cb.chunks_exact_mut(self.c_stride))
            .zip(cr.chunks_exact_mut(self.c_stride))
            .enumerate()
        {
            let first = group * self.vertical;
            let active = self.vertical.min(self.height - first);
            for offset in 0..active {
                let row = offset * stride..(offset + 1) * stride;
                let y = &mut y_rows[row.clone()];
                let cb = &mut blue_rows[row.clone()];
                let cr = &mut red_rows[row];
                convert(
                    first + offset,
                    &mut y[..width],
                    &mut cb[..width],
                    &mut cr[..width],
                );
                for plane in [y, cb, cr] {
                    let edge = plane[width - 1];
                    plane[width..].fill(edge);
                }
            }
            if active < self.vertical {
                extend_bottom(y_rows, stride, active);
                extend_bottom(&mut blue_rows, stride, active);
                extend_bottom(&mut red_rows, stride, active);
            }
            reduce(&blue_rows, cb);
            reduce(&red_rows, cr);
        }
        Ok(())
    }
}

fn extend_bottom(rows: &mut [u8], stride: usize, active: usize) {
    for start in (active * stride..rows.len()).step_by(stride) {
        rows.copy_within((active - 1) * stride..active * stride, start);
    }
}

// Standalone YUV uses round-half-up even for H2V1 and H2V2. JPEG compression
// alternates the bias for those modes, so its reducer is not interchangeable.
fn reduce_chroma<const H: usize, const V: usize>(rows: &[u8], out: &mut [u8]) {
    let stride = out.len() * H;
    let count = (H * V) as u16;
    for (x, sample) in out.iter_mut().enumerate() {
        let mut sum: u16 = count / 2;
        for dy in 0..V {
            for dx in 0..H {
                sum += u16::from(rows[dy * stride + x * H + dx]);
            }
        }
        *sample = (sum / count) as u8;
    }
}

// ──────────────────────────────────────────────
// YUV → JPEG (compress from YUV)
// ──────────────────────────────────────────────

/// Compress packed YUV buffer to JPEG.
///
/// The packed YUV buffer must contain Y, then Cb, then Cr planes concatenated.
/// For grayscale (single-plane), pass only the Y data.
pub fn compress_from_yuv(
    yuv_buf: &[u8],
    width: usize,
    height: usize,
    subsampling: Subsampling,
    quality: u8,
) -> Result<Vec<u8>> {
    // Split the packed buffer into planes
    let y_size: usize = yuv_plane_size(0, width, height, subsampling);
    let cb_size: usize = yuv_plane_size(1, width, height, subsampling);
    let cr_size: usize = yuv_plane_size(2, width, height, subsampling);

    // Detect if this is a grayscale buffer (just Y plane)
    let is_grayscale: bool = yuv_buf.len() == y_size && cb_size > 0;

    if is_grayscale {
        let y_plane: &[u8] = &yuv_buf[..y_size];
        let y_w: usize = yuv_plane_width(0, width, subsampling);
        let y_h: usize = yuv_plane_height(0, height, subsampling);
        compress_raw(
            &[y_plane],
            &[y_w],
            &[y_h],
            width,
            height,
            quality,
            Subsampling::S444,
        )
    } else {
        // A gate, so the sum is checked: three plane sizes each bounded by
        // `isize::MAX` can still exceed it together, and a wrapped total
        // compares below the caller's length (P4-139 chunk 2).
        let expected_total: usize = checked_sum_of_planes(y_size, cb_size, cr_size)?;
        if yuv_buf.len() < expected_total {
            return Err(JpegError::BufferTooSmall {
                need: expected_total,
                got: yuv_buf.len(),
            });
        }

        let y_plane: &[u8] = &yuv_buf[..y_size];
        let cb_plane: &[u8] = &yuv_buf[y_size..y_size + cb_size];
        let cr_plane: &[u8] = &yuv_buf[y_size + cb_size..y_size + cb_size + cr_size];

        let y_w: usize = yuv_plane_width(0, width, subsampling);
        let y_h: usize = yuv_plane_height(0, height, subsampling);
        let cb_w: usize = yuv_plane_width(1, width, subsampling);
        let cb_h: usize = yuv_plane_height(1, height, subsampling);

        compress_raw(
            &[y_plane, cb_plane, cr_plane],
            &[y_w, cb_w, cb_w],
            &[y_h, cb_h, cb_h],
            width,
            height,
            quality,
            subsampling,
        )
    }
}

/// Compress planar YUV buffers to JPEG.
///
/// `planes` should be `[Y, Cb, Cr]` for color, or `[Y]` for grayscale.
pub fn compress_from_yuv_planes(
    planes: &[&[u8]],
    width: usize,
    height: usize,
    subsampling: Subsampling,
    quality: u8,
) -> Result<Vec<u8>> {
    let is_grayscale: bool = planes.len() == 1;
    if !is_grayscale && planes.len() != 3 {
        return Err(JpegError::CorruptData(format!(
            "expected 1 (grayscale) or 3 (YCbCr) planes, got {}",
            planes.len()
        )));
    }

    if is_grayscale {
        let y_w: usize = yuv_plane_width(0, width, subsampling);
        let y_h: usize = yuv_plane_height(0, height, subsampling);
        compress_raw(
            planes,
            &[y_w],
            &[y_h],
            width,
            height,
            quality,
            Subsampling::S444,
        )
    } else {
        let y_w: usize = yuv_plane_width(0, width, subsampling);
        let y_h: usize = yuv_plane_height(0, height, subsampling);
        let cb_w: usize = yuv_plane_width(1, width, subsampling);
        let cb_h: usize = yuv_plane_height(1, height, subsampling);

        compress_raw(
            planes,
            &[y_w, cb_w, cb_w],
            &[y_h, cb_h, cb_h],
            width,
            height,
            quality,
            subsampling,
        )
    }
}

// ──────────────────────────────────────────────
// JPEG → YUV (decompress to YUV)
// ──────────────────────────────────────────────

/// Decompress JPEG to packed YUV buffer.
///
/// Returns `(yuv_buf, width, height, subsampling)`.
/// The packed buffer has Y plane first, then Cb, then Cr.
/// For grayscale JPEGs, only the Y plane is returned.
///
/// Like [`decompress_to_yuv_planes`], a 4-component (CMYK/YCCK) source packs
/// **four** planes, not three — see that function's note on the TurboJPEG
/// C ABI, which rejects such frames rather than emitting the fourth.
pub fn decompress_to_yuv(data: &[u8]) -> Result<(Vec<u8>, usize, usize, Subsampling)> {
    let (planes, width, height, subsampling) = decompress_to_yuv_planes(data)?;

    let total_size: usize = planes.iter().map(|p| p.len()).sum();
    let mut packed: Vec<u8> = Vec::with_capacity(total_size);
    for plane in &planes {
        packed.extend_from_slice(plane);
    }
    Ok((packed, width, height, subsampling))
}

/// Decompress JPEG to separate Y/Cb/Cr plane buffers.
///
/// Returns `(planes, width, height, subsampling)`.
///
/// One plane per SOF component: 1 for grayscale, 3 for YCbCr, and **4 for a
/// CMYK/YCCK source** — the plane count comes from the frame, not from the
/// Y/Cb/Cr naming. The TurboJPEG C ABI models only 1 or 3 planes, so
/// `tj3DecompressToYUV8` / `tj3DecompressToYUVPlanes8` reject a 4-component
/// frame rather than passing the fourth plane on (P4-125); a Rust caller that
/// sizes buffers for three planes must apply the same check itself.
pub fn decompress_to_yuv_planes(data: &[u8]) -> Result<(Vec<Vec<u8>>, usize, usize, Subsampling)> {
    yuv_planes_from_raw(decompress_raw(data)?)
}

/// The plane trimming [`decompress_to_yuv_planes`] applies to a raw decode,
/// shared with `TjHandle::decompress_to_yuv_planes`, which decodes under the
/// handle's limits rather than the defaults.
pub(crate) fn yuv_planes_from_raw(
    raw: crate::api::raw_data::RawImage,
) -> Result<(Vec<Vec<u8>>, usize, usize, Subsampling)> {
    // Determine subsampling from raw plane dimensions
    let subsampling: Subsampling = detect_subsampling(&raw)?;

    // The raw planes from decompress_raw may be MCU-aligned (larger than needed).
    // We need to trim them to the exact YUV plane sizes.
    let width: usize = raw.width;
    let height: usize = raw.height;
    let n_comps: usize = raw.num_components;

    let mut planes: Vec<Vec<u8>> = Vec::with_capacity(n_comps);

    for comp in 0..n_comps {
        // Components 0..=2 are Y/Cb/Cr and follow the subsampling model. A
        // 4-component CMYK/YCCK frame's fourth component is the K channel,
        // which carries **full resolution** — it is not a third chroma plane.
        // Sizing it through the chroma rule truncated it to the chroma
        // dimensions, silently dropping three quarters of K on a 4:2:0 frame
        // (issue #466, P4-126 criterion 4). The helpers now reject index >= 3
        // outright, so the luma rule is applied explicitly here.
        let luma_like: bool = comp == 0 || comp >= 3;
        let dim_component: usize = if luma_like { 0 } else { comp };
        let target_w: usize = yuv_plane_width(dim_component, width, subsampling);
        let target_h: usize = yuv_plane_height(dim_component, height, subsampling);
        let target_size: usize = target_w * target_h;
        let raw_w: usize = raw.plane_widths[comp];
        let raw_h: usize = raw.plane_heights[comp];

        if raw_w == target_w && raw_h == target_h {
            // Exact match, use as-is
            planes.push(raw.planes[comp][..target_size].to_vec());
        } else {
            // Need to extract a sub-region
            let mut plane: Vec<u8> = vec![0u8; target_size];
            let copy_w: usize = target_w.min(raw_w);
            let copy_h: usize = target_h.min(raw_h);

            for row in 0..copy_h {
                let src_start: usize = row * raw_w;
                let dst_start: usize = row * target_w;
                plane[dst_start..dst_start + copy_w]
                    .copy_from_slice(&raw.planes[comp][src_start..src_start + copy_w]);
                // Replicate last column if target is wider
                if copy_w < target_w && copy_w > 0 {
                    let last_val: u8 = plane[dst_start + copy_w - 1];
                    for col in copy_w..target_w {
                        plane[dst_start + col] = last_val;
                    }
                }
            }
            // Replicate last row if target is taller
            if copy_h < target_h && copy_h > 0 {
                let last_row_start: usize = (copy_h - 1) * target_w;
                for row in copy_h..target_h {
                    let dst_start: usize = row * target_w;
                    plane.copy_within(last_row_start..last_row_start + target_w, dst_start);
                }
            }
            planes.push(plane);
        }
    }

    Ok((planes, width, height, subsampling))
}

/// A caller-owned destination plane for [`decompress_to_yuv_planes_into`].
#[derive(Debug)]
pub struct YuvPlaneMut<'a> {
    data: &'a mut [u8],
    stride: usize,
}

impl<'a> YuvPlaneMut<'a> {
    /// `data` receives the plane's rows `stride` bytes apart; `0` means
    /// tightly packed (the TurboJPEG convention). Bytes between a row's end
    /// and the next row's start are never written.
    pub fn new(data: &'a mut [u8], stride: usize) -> Self {
        Self { data, stride }
    }
}

/// [`decompress_to_yuv_planes`] into planes the caller owns: the same
/// samples, written row by row at each plane's stride.
///
/// Plane `i` must hold [`crate::yuv_plane_width`]`(i, width, subsampling)` x
/// [`crate::yuv_plane_height`]`(i, height, subsampling)` samples at its
/// stride (a 4-component frame's fourth plane is sized like the luma plane,
/// as in `decompress_to_yuv_planes`). Read the header first
/// ([`crate::Decoder::header`] / [`crate::Decoder::jpeg_subsampling`]) to
/// size them. The decode runs through [`crate::Decoder::into_raw_strips`],
/// so a single-scan Huffman stream is written one iMCU row at a time with no
/// whole-image staging.
///
/// This decodes with the default limits and in strict mode; to set limits,
/// leniency or a resync strategy, configure a [`crate::Decoder`] and call
/// [`crate::Decoder::decode_yuv_planes_into`] (or
/// [`crate::Decoder::decode_yuv_planes_into_with_warnings`] to keep the
/// warnings a lenient decode recovers from).
///
/// Returns `(width, height, subsampling)`, as `decompress_to_yuv_planes`
/// does.
///
/// # Errors
///
/// Every destination is checked before any entropy decoding: a plane count
/// other than the frame's component count, a stride below the plane width
/// and a buffer too short for its plane are refused and nothing is written.
/// A subsampling TurboJPEG cannot name is refused as in the owned form.
///
/// A decode error after those checks (a corrupt or truncated stream) can
/// leave the planes partly written: the rows of every iMCU row decoded
/// before the error hold their samples, and the rest of each plane is left
/// as it was.
pub fn decompress_to_yuv_planes_into(
    data: &[u8],
    planes: &mut [YuvPlaneMut<'_>],
) -> Result<(usize, usize, Subsampling)> {
    Decoder::new(data)?.decode_yuv_planes_into(planes)
}

/// The body of [`crate::Decoder::decode_yuv_planes_into_with_warnings`]:
/// `reader`'s strips trimmed and edge-replicated into `planes` as
/// `yuv_planes_from_raw` trims whole planes.
pub(crate) fn yuv_planes_into(
    mut reader: RawStripReader<'_>,
    planes: &mut [YuvPlaneMut<'_>],
) -> Result<((usize, usize, Subsampling), Vec<DecodeWarning>)> {
    let geometry: RawGeometry = reader.geometry().clone();
    let n_comps: usize = geometry.components.len();
    let padded_widths: Vec<usize> = geometry.components.iter().map(|c| c.padded_width).collect();
    let padded_heights: Vec<usize> = geometry
        .components
        .iter()
        .map(|c| geometry.strip_count * c.rows_per_strip)
        .collect();
    let subsampling: Subsampling =
        detect_subsampling_from_planes(n_comps, &padded_widths, &padded_heights)?;
    let (width, height): (usize, usize) = (geometry.width, geometry.height);

    if planes.len() != n_comps {
        return Err(JpegError::Unsupported(format!(
            "{} destination planes for a {}-component frame",
            planes.len(),
            n_comps
        )));
    }
    let mut targets: Vec<PlaneTarget> = Vec::with_capacity(n_comps);
    for (comp, plane) in planes.iter().enumerate() {
        // As in `yuv_planes_from_raw`: a fourth (K) component is full size.
        let dim_component: usize = if comp == 0 || comp >= 3 { 0 } else { comp };
        let target_w: usize = yuv_plane_width(dim_component, width, subsampling);
        let target_h: usize = yuv_plane_height(dim_component, height, subsampling);
        let layout: ImageLayout =
            ImageLayout::strided(target_w, target_h, 1, plane.stride, "YUV destination plane")?;
        if plane.data.len() < layout.total_bytes() {
            return Err(JpegError::BufferTooSmall {
                need: layout.total_bytes(),
                got: plane.data.len(),
            });
        }
        targets.push(PlaneTarget {
            layout,
            raw_width: padded_widths[comp],
            raw_height: padded_heights[comp],
        });
    }

    while let Some(strip) = reader.next_strip()? {
        for source in strip.planes() {
            let comp: usize = source.component();
            let layout: ImageLayout = targets[comp].layout;
            let copy_w: usize = layout.width().min(targets[comp].raw_width);
            for (offset, row) in source.padded_rows().enumerate() {
                let y: usize = source.first_row() + offset;
                if y >= layout.height() {
                    break;
                }
                write_yuv_row(&mut planes[comp], &layout, y, &row[..copy_w]);
            }
        }
    }
    let warnings: Vec<DecodeWarning> = reader.finish()?;

    // A plane taller than the MCU-aligned raw plane repeats its last raw
    // row, as `yuv_planes_from_raw` does.
    for (comp, target) in targets.iter().enumerate() {
        let layout: ImageLayout = target.layout;
        let copy_h: usize = layout.height().min(target.raw_height);
        if copy_h == 0 || copy_h == layout.height() {
            continue;
        }
        let last: usize = layout.row_offset(copy_h - 1);
        for y in copy_h..layout.height() {
            let start: usize = layout.row_offset(y);
            planes[comp]
                .data
                .copy_within(last..last + layout.row_bytes(), start);
        }
    }
    Ok(((width, height, subsampling), warnings))
}

/// One destination plane's geometry next to the raw plane it is cut from.
struct PlaneTarget {
    layout: ImageLayout,
    /// MCU-padded width of the raw plane: how many samples a row can copy.
    raw_width: usize,
    /// MCU-padded height of the raw plane: rows past it repeat the last one.
    raw_height: usize,
}

/// Row `y` of a destination plane: `samples`, then the last sample repeated
/// to the plane width (`yuv_planes_from_raw`'s column rule).
fn write_yuv_row(plane: &mut YuvPlaneMut<'_>, layout: &ImageLayout, y: usize, samples: &[u8]) {
    let start: usize = layout.row_offset(y);
    let row: &mut [u8] = &mut plane.data[start..start + layout.row_bytes()];
    row[..samples.len()].copy_from_slice(samples);
    if let Some(&last) = samples.last() {
        row[samples.len()..].fill(last);
    }
}

/// The geometry of one component in [`turbojpeg_yuv_planes`]: its sampling
/// factors.
pub(crate) type ComponentSampling = (usize, usize);

/// Bytes [`turbojpeg_yuv_planes`] and the raw decode feeding it allocate for
/// a frame at IDCT size `block`: the MCU-padded raw component planes, the
/// scratch rows and the output planes. A scaled decode outgrows the 1/1
/// estimate `Decoder` checks (4x at 2/1), so the YUV path checks this one too.
#[allow(clippy::too_many_arguments)]
pub(crate) fn turbojpeg_yuv_estimate(
    sampling: &[ComponentSampling],
    image_width: usize,
    image_height: usize,
    block: usize,
    out_width: usize,
    out_height: usize,
    subsampling: Subsampling,
) -> u64 {
    let max_h: usize = sampling.iter().map(|&(h, _)| h).max().unwrap_or(1);
    let max_v: usize = sampling.iter().map(|&(_, v)| v).max().unwrap_or(1);
    let mcus_x: u64 = image_width.div_ceil(max_h * 8) as u64;
    let mcus_y: u64 = image_height.div_ceil(max_v * 8) as u64;
    let block: u64 = block as u64;
    sampling
        .iter()
        .enumerate()
        .fold(0u64, |total: u64, (component, &(h, v))| {
            let raw: u64 = (mcus_x * h as u64 * block).saturating_mul(mcus_y * v as u64 * block);
            let scratch: u64 = ((image_width * h).div_ceil(max_h * 8) as u64 * block)
                .saturating_mul(v as u64 * block);
            let dim_component: usize = if component >= 3 { 0 } else { component };
            let plane: u64 = (yuv_plane_width(dim_component, out_width, subsampling) as u64)
                .saturating_mul(yuv_plane_height(dim_component, out_height, subsampling) as u64);
            total
                .saturating_add(raw)
                .saturating_add(scratch)
                .saturating_add(plane)
        })
}

/// YUV planes exactly as `tj3DecompressToYUVPlanes8` writes them
/// (`turbojpeg.c:2241-2344`), from a raw decode whose blocks were
/// reconstructed at `block` x `block` samples (the scaled IDCT size,
/// `dctsize`).
///
/// Each plane is `yuv_plane_width` x `yuv_plane_height` of the scaled frame
/// (`out_width` x `out_height`). Upstream decodes one iMCU row at a time into
/// a scratch buffer holding, for each component in turn, `v_samp * dctsize`
/// rows of `width_in_blocks * dctsize` samples, and copies `pw` bytes from
/// each scratch row into the plane. Two consequences fall outside the image
/// and are reproduced here because they are what stock writes:
///
/// - When `pw` exceeds the scratch row (an odd `width_in_blocks * dctsize`
///   under a two-sample plane padding), the copy runs on into the next
///   scratch row — of the same component, or of the next one after its last
///   row. Past the last component's last row upstream reads beyond its own
///   allocation; those bytes are undefined there and zero here.
/// - libjpeg writes only the block rows the component has
///   (`height_in_blocks`), so on the last iMCU row the remaining scratch rows
///   still hold the previous iMCU row's samples, and that is what a padding
///   row receives.
///
/// Every sample of the scaled image itself is the plain IDCT output.
#[allow(clippy::too_many_arguments)]
pub(crate) fn turbojpeg_yuv_planes(
    raw: &crate::api::raw_data::RawImage,
    sampling: &[ComponentSampling],
    image_width: usize,
    image_height: usize,
    block: usize,
    out_width: usize,
    out_height: usize,
    subsampling: Subsampling,
) -> Result<Vec<Vec<u8>>> {
    let max_h: usize = sampling.iter().map(|&(h, _)| h).max().unwrap_or(1);
    let max_v: usize = sampling.iter().map(|&(_, v)| v).max().unwrap_or(1);
    let components: usize = sampling.len();
    // Per component: scratch row width, scratch rows per iMCU row, block rows,
    // plane width, plane height, offset of its scratch rows.
    let mut layout: Vec<(usize, usize, usize, usize, usize, usize)> =
        Vec::with_capacity(components);
    let mut scratch_len: usize = 0;
    for (component, &(h, v)) in sampling.iter().enumerate() {
        let width_in_blocks: usize = (image_width * h).div_ceil(max_h * 8);
        let height_in_blocks: usize = (image_height * v).div_ceil(max_v * 8);
        let scratch_width: usize = width_in_blocks * block;
        let scratch_rows: usize = v * block;
        let dim_component: usize = if component >= 3 { 0 } else { component };
        let plane_width: usize = yuv_plane_width(dim_component, out_width, subsampling);
        let plane_height: usize = yuv_plane_height(dim_component, out_height, subsampling);
        if raw.plane_widths[component] < scratch_width {
            return Err(JpegError::CorruptData(format!(
                "raw plane {component} is {} samples wide, the component needs {scratch_width}",
                raw.plane_widths[component]
            )));
        }
        layout.push((
            scratch_width,
            scratch_rows,
            height_in_blocks,
            plane_width,
            plane_height,
            scratch_len,
        ));
        let component_len: usize = crate::common::layout::checked_span(
            &[scratch_width, scratch_rows],
            "YUV scratch rows",
        )?;
        scratch_len = scratch_len
            .checked_add(component_len)
            .ok_or_else(|| JpegError::CorruptData("YUV scratch size overflows".to_string()))?;
    }
    // Upstream's scratch is `malloc`ed and never cleared; a row read before
    // libjpeg first writes it is undefined there and zero here. Sized and
    // allocated fallibly: an upscaled frame can be large, and an allocator
    // abort is not something the C ABI's unwind guard can turn into -1.
    let mut scratch: Vec<u8> =
        crate::common::try_alloc::try_filled_vec(scratch_len, 0u8, "YUV scratch")?;
    let mut planes: Vec<Vec<u8>> = Vec::with_capacity(layout.len());
    for &(_, _, _, plane_width, plane_height, _) in &layout {
        let plane_len: usize =
            crate::common::layout::checked_span(&[plane_width, plane_height], "YUV plane")?;
        planes.push(crate::common::try_alloc::try_filled_vec(
            plane_len,
            0u8,
            "YUV plane",
        )?);
    }
    let imcu_rows: usize = out_height.div_ceil(max_v * block);
    for imcu_row in 0..imcu_rows {
        // What `jpeg_read_raw_data` writes into the scratch: the component's
        // existing block rows only.
        for (component, &(scratch_width, scratch_rows, height_in_blocks, _, _, offset)) in
            layout.iter().enumerate()
        {
            let raw_width: usize = raw.plane_widths[component];
            let raw_plane: &[u8] = &raw.planes[component];
            for row in 0..scratch_rows {
                let block_row: usize = imcu_row * sampling[component].1 + row / block;
                if block_row >= height_in_blocks {
                    continue;
                }
                let source: usize = (imcu_row * scratch_rows + row) * raw_width;
                let target: usize = offset + row * scratch_width;
                scratch[target..target + scratch_width]
                    .copy_from_slice(&raw_plane[source..source + scratch_width]);
            }
        }
        // The copy into the planes: `pw` bytes from each scratch row, for the
        // rows the plane still has.
        for (component, &(scratch_width, scratch_rows, _, plane_width, plane_height, offset)) in
            layout.iter().enumerate()
        {
            let first_row: usize = imcu_row * scratch_rows;
            let rows: usize = scratch_rows.min(plane_height.saturating_sub(first_row));
            for row in 0..rows {
                let source: usize = offset + row * scratch_width;
                let available: usize = scratch_len.saturating_sub(source).min(plane_width);
                let target: usize = (first_row + row) * plane_width;
                planes[component][target..target + available]
                    .copy_from_slice(&scratch[source..source + available]);
            }
        }
    }
    Ok(planes)
}

/// Detect chroma subsampling from raw plane dimensions.
fn detect_subsampling(raw: &crate::api::raw_data::RawImage) -> Result<Subsampling> {
    detect_subsampling_from_planes(raw.num_components, &raw.plane_widths, &raw.plane_heights)
}

/// [`detect_subsampling`] from the MCU-padded plane dimensions alone, which a
/// strip decode knows from the header before any plane exists.
fn detect_subsampling_from_planes(
    num_components: usize,
    plane_widths: &[usize],
    plane_heights: &[usize],
) -> Result<Subsampling> {
    if num_components == 1 {
        return Ok(Subsampling::S444);
    }
    if num_components < 3 {
        return Err(JpegError::CorruptData(format!(
            "unexpected component count: {}",
            num_components
        )));
    }
    // A zero-height (DNL) frame has empty planes, and the ratios below would
    // divide by zero; libjpeg refuses such a frame (`JERR_EMPTY_IMAGE`).
    if plane_widths[..2].contains(&0) || plane_heights[..2].contains(&0) {
        return Err(JpegError::CorruptData(
            "empty JPEG image (DNL not supported)".to_string(),
        ));
    }

    let y_w: usize = plane_widths[0];
    let y_h: usize = plane_heights[0];
    let cb_w: usize = plane_widths[1];
    let cb_h: usize = plane_heights[1];

    // Compute ratios (use ceiling division for non-exact multiples)
    let h_ratio: usize = y_w.div_ceil(cb_w);
    let v_ratio: usize = y_h.div_ceil(cb_h);

    match (h_ratio, v_ratio) {
        (1, 1) => Ok(Subsampling::S444),
        (2, 1) => Ok(Subsampling::S422),
        (2, 2) => Ok(Subsampling::S420),
        (1, 2) => Ok(Subsampling::S440),
        (4, 1) => Ok(Subsampling::S411),
        (1, 4) => Ok(Subsampling::S441),
        (4, 2) => Ok(Subsampling::S410),
        (2, 4) => Ok(Subsampling::S24),
        _ => Err(JpegError::CorruptData(format!(
            "unrecognized chroma subsampling ratio {}:{} (Y={}x{}, Cb={}x{})",
            h_ratio, v_ratio, y_w, y_h, cb_w, cb_h
        ))),
    }
}

// ──────────────────────────────────────────────
// YUV → RGB (color conversion only, no JPEG)
// ──────────────────────────────────────────────

/// Convert packed YUV buffer to RGB pixels.
///
/// The packed buffer must have Y, Cb, Cr planes concatenated.
/// For grayscale, only the Y plane is expected. CMYK output is unsupported.
pub fn decode_yuv(
    yuv_buf: &[u8],
    width: usize,
    height: usize,
    subsampling: Subsampling,
    pixel_format: PixelFormat,
) -> Result<Vec<u8>> {
    let layout = YuvLayout::new(width, height, subsampling)?;
    if pixel_format == PixelFormat::Grayscale || yuv_buf.len() == layout.y_len {
        return layout.decode(yuv_buf, None, pixel_format);
    }
    let total = layout.packed_len()?;
    require_len(yuv_buf, total)?;
    let (y, chroma) = yuv_buf[..total].split_at(layout.y_len);
    layout.decode(y, Some(chroma.split_at(layout.c_len)), pixel_format)
}

/// Convert planar YUV buffers to RGB pixels.
///
/// `planes` should be `[Y, Cb, Cr]` for color, or `[Y]` for grayscale.
/// The luma stride is the padded plane width. Padding after its last
/// active sample may be omitted. Short inputs return [`JpegError::BufferTooSmall`].
/// CMYK output is unsupported.
pub fn decode_yuv_planes(
    planes: &[&[u8]],
    width: usize,
    height: usize,
    subsampling: Subsampling,
    pixel_format: PixelFormat,
) -> Result<Vec<u8>> {
    let (y, chroma) = match planes {
        [y] => (*y, None),
        [y, cb, cr] => (*y, Some((*cb, *cr))),
        _ => {
            return Err(JpegError::CorruptData(format!(
                "expected 1 (grayscale) or 3 (YCbCr) planes, got {}",
                planes.len()
            )))
        }
    };
    YuvLayout::new(width, height, subsampling)?.decode(y, chroma, pixel_format)
}

fn require_len(plane: &[u8], need: usize) -> Result<()> {
    if plane.len() < need {
        return Err(JpegError::BufferTooSmall {
            need,
            got: plane.len(),
        });
    }
    Ok(())
}

impl YuvLayout {
    fn decode(
        &self,
        y: &[u8],
        chroma: Option<(&[u8], &[u8])>,
        format: PixelFormat,
    ) -> Result<Vec<u8>> {
        let width = self.width;
        let layout =
            ImageLayout::packed(width, self.height, format.bytes_per_pixel(), "YUV output")?;
        // A borrowed plane need not include the padding beyond the last
        // accessed pixel. Every chroma sample is used, even at an odd edge.
        require_len(y, (self.height - 1) * self.y_stride + width)?;
        if let Some((cb, cr)) = chroma {
            require_len(cb, self.c_len)?;
            require_len(cr, self.c_len)?;
        }
        if format == PixelFormat::Cmyk {
            return Err(JpegError::CorruptData(
                "CMYK output is not supported for YUV decode".to_string(),
            ));
        }
        let mut output = try_zeroed_bytes(layout.total_bytes(), "YUV output")?;
        let y_row = |row: usize| &y[row * self.y_stride..][..width];
        if format == PixelFormat::Grayscale {
            for (row, dst) in output.chunks_exact_mut(width).enumerate() {
                dst.copy_from_slice(y_row(row));
            }
            return Ok(output);
        }

        let scalar = crate::simd::scalar_requested();
        let rgb_row = if scalar {
            crate::decode::color::ycbcr_to_rgb_row
        } else {
            crate::simd::detect_native().ycbcr_to_rgb_row
        };
        let out_stride = layout.row_bytes();
        let convert = |y: &[u8], cb: &[u8], cr: &[u8], dst: &mut [u8]| {
            if format == PixelFormat::Rgb {
                rgb_row(y, cb, cr, dst, width);
            } else if scalar {
                Decoder::convert_other_packed_row::<false>(format, y, cb, cr, dst, width, None);
            } else {
                Decoder::convert_other_packed_row::<true>(format, y, cb, cr, dst, width, None);
            }
        };

        let Some((cb, cr)) = chroma else {
            // With neutral chroma, the same conversion handles every packed
            // output layout, including native-endian RGB565.
            let mut neutral = try_zeroed_bytes(width, "neutral chroma")?;
            neutral.fill(128);
            for (row, dst) in output.chunks_exact_mut(out_stride).enumerate() {
                convert(y_row(row), &neutral, &neutral, dst);
            }
            return Ok(output);
        };

        let merged = !scalar && format == PixelFormat::Rgb && self.horizontal == 2;
        let expand = !merged && self.horizontal > 1;
        let scratch = if expand { width } else { 0 };
        let mut blue_row = try_zeroed_bytes(scratch, "Cb row")?;
        let mut red_row = try_zeroed_bytes(scratch, "Cr row")?;
        for (group, (cb, cr)) in cb[..self.c_len]
            .chunks_exact(self.c_stride)
            .zip(cr.chunks_exact(self.c_stride))
            .enumerate()
        {
            let first = group * self.vertical;
            let end = (first + self.vertical).min(self.height);
            let dst = &mut output[first * out_stride..end * out_stride];
            if merged {
                for (index, pair) in dst.chunks_mut(2 * out_stride).enumerate() {
                    let row = first + index * 2;
                    let (top, bottom) = pair.split_at_mut(out_stride);
                    if bottom.is_empty() {
                        Decoder::merged_h2v1(y_row(row), cb, cr, top, width);
                    } else {
                        Decoder::merged_h2v2(
                            y_row(row),
                            y_row(row + 1),
                            cb,
                            cr,
                            top,
                            bottom,
                            width,
                        );
                    }
                }
                continue;
            }
            // Reuse each expanded pair for every luma row in the group.
            let (cb, cr) = if expand {
                expand_row(cb, &mut blue_row, self.horizontal);
                expand_row(cr, &mut red_row, self.horizontal);
                (&blue_row[..], &red_row[..])
            } else {
                (cb, cr)
            };
            for (offset, row) in dst.chunks_exact_mut(out_stride).enumerate() {
                convert(y_row(first + offset), cb, cr, row);
            }
        }
        Ok(output)
    }
}

fn expand_row(src: &[u8], dst: &mut [u8], factor: usize) {
    // Keep the repeat count constant in the inner loop and handle the
    // partial group once at the right edge.
    fn repeat<const N: usize>(src: &[u8], dst: &mut [u8]) {
        let mut groups = dst.chunks_exact_mut(N);
        for (&sample, group) in src.iter().zip(&mut groups) {
            group.copy_from_slice(&[sample; N]);
        }
        let tail = groups.into_remainder();
        if !tail.is_empty() {
            tail.fill(src[src.len() - 1]);
        }
    }
    match factor {
        2 => repeat::<2>(src, dst),
        4 => repeat::<4>(src, dst),
        _ => unreachable!("only horizontally subsampled rows are expanded"),
    }
}

//! Shared SOF1 block decoder for interleaved and raw 12-bit output.
//! The raw API returns padded planes. RGB, CMYK and grayscale conversion
//! only need the current and preceding iMCU rows.

use super::bitstream::{check_segment_end, short_segment_error, BitReader};
use super::marker::{JpegMetadata, MarkerReader};
use super::{huffman, idct};
use crate::api::precision::Image12;
use crate::api::raw_data_12::RawImage12;
use crate::common::error::{DecodeWarning, JpegError, Result};
use crate::common::huffman_table::HuffmanTable;
use crate::common::layout::checked_span;
use crate::common::quant_table::QuantTable;
use crate::common::try_alloc::{try_filled_vec, try_with_capacity};
use crate::common::types::{ColorSpace, DecodeLimits, FrameHeader, PixelFormat, MAX_COMPONENTS};
use alloc::{format, vec::Vec};

struct Component<'a> {
    frame_index: usize,
    dc: &'a HuffmanTable,
    ac: &'a HuffmanTable,
    quant: &'a QuantTable,
}

struct Plane {
    h_blocks: usize,
    v_blocks: usize,
    stride: usize,
    rows: usize,
    h_expand: usize,
    v_expand: usize,
    samples: Vec<i16>,
    expanded: Vec<i16>,
}

struct Scan<'a> {
    columns: usize,
    rows: usize,
    mcu_height: usize,
    lookahead: usize,
    components: Vec<Component<'a>>,
    planes: Vec<Plane>,
    bits: BitReader<'a>,
    previous_dc: [i64; MAX_COMPONENTS],
    restart_interval: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Output {
    Raw,
    Interleaved,
    Bytes(PixelFormat, bool),
}

fn header(data: &[u8], limits: &DecodeLimits, output: Output) -> Result<JpegMetadata> {
    let mut reader = MarkerReader::new(data);
    reader.set_scan_cap(limits.max_scans);
    let metadata = reader.read_markers()?;
    let frame = &metadata.frame;
    limits.check_frame(frame.width as usize, frame.height as usize)?;
    limits.check_scans(metadata.scans.len())?;
    let name = match output {
        Output::Raw => "decompress_raw_12",
        Output::Interleaved | Output::Bytes(..) => "decompress_12bit",
    };
    if frame.precision != 12 {
        return Err(JpegError::Unsupported(format!(
            "{name} requires precision=12, got {}",
            frame.precision
        )));
    }
    if frame.is_lossless {
        return Err(JpegError::Unsupported(format!(
            "{name} does not support lossless JPEG"
        )));
    }
    Ok(metadata)
}

struct Layout {
    columns: usize,
    rows: usize,
    mcu_height: usize,
    lookahead: usize,
    planes: Vec<Plane>,
    bytes: u64,
}

impl Layout {
    fn new(frame: &FrameHeader, output: Output) -> Result<Self> {
        let width = frame.width as usize;
        let height = frame.height as usize;
        let count = frame.components.len();
        let max_h = frame
            .components
            .iter()
            .map(|c| usize::from(c.horizontal_sampling))
            .max()
            .unwrap_or(1);
        let max_v = frame
            .components
            .iter()
            .map(|c| usize::from(c.vertical_sampling))
            .max()
            .unwrap_or(1);
        // In a single-component scan a data unit is one MCU (jdinput.c).
        // The SOF sampling factors still describe the raw iMCU padding.
        let single = count == 1;
        let columns = width.div_ceil(if single { 8 } else { max_h * 8 });
        let mcu_height = if single { 8 } else { max_v * 8 };
        let rows = height.div_ceil(mcu_height);
        let interleaved = output != Output::Raw;
        // Only h1v2 and the wide h2v2 triangle filter use a neighbor
        // across a group boundary. Other layouts can reuse a single strip.
        let lookahead = usize::from(
            interleaved
                && frame.components.iter().any(|c| {
                    let h = usize::from(c.horizontal_sampling);
                    let v = usize::from(c.vertical_sampling);
                    max_v == 2 * v && (max_h == h || (max_h == 2 * h && width > 4))
                }),
        );
        let stored_rows = if interleaved {
            rows.min(1 + lookahead)
        } else {
            rows
        };
        // A SOF dimension is u16. At most four planes are padded by less
        // than 32 samples per dimension, so all byte counts fit in u64.
        let mut sample_count = 0u64;
        let mut planes = try_with_capacity(count, "12-bit plane descriptors")?;
        for (i, c) in frame.components.iter().enumerate() {
            let h_blocks = usize::from(c.horizontal_sampling);
            let v_blocks = usize::from(c.vertical_sampling);
            if h_blocks == 0 || v_blocks == 0 {
                return Err(JpegError::CorruptData(format!(
                    "12-bit component {i} has zero sampling factor"
                )));
            }
            if interleaved && (!max_h.is_multiple_of(h_blocks) || !max_v.is_multiple_of(v_blocks)) {
                return Err(JpegError::Unsupported(format!(
                    "12-bit component {i} sampling {h_blocks}x{v_blocks} is not supported because it is not an integral divisor of maximum sampling {max_h}x{max_v}"
                )));
            }
            let (stride, rows, h_blocks, v_blocks) = if single {
                if interleaved {
                    (columns * 8, stored_rows * 8, 1, 1)
                } else {
                    (
                        columns.next_multiple_of(h_blocks) * 8,
                        rows.next_multiple_of(v_blocks) * 8,
                        1,
                        1,
                    )
                }
            } else {
                (
                    columns * h_blocks * 8,
                    stored_rows * v_blocks * 8,
                    h_blocks,
                    v_blocks,
                )
            };
            let h_expand = if interleaved && !single {
                max_h / h_blocks
            } else {
                1
            };
            let v_expand = if interleaved && !single {
                max_v / v_blocks
            } else {
                1
            };
            sample_count += stride as u64 * rows as u64;
            if h_expand != 1 || v_expand != 1 {
                sample_count += width as u64;
            }
            planes.push(Plane {
                h_blocks,
                v_blocks,
                stride,
                rows,
                h_expand,
                v_expand,
                samples: Vec::new(),
                expanded: Vec::new(),
            });
        }
        let width = width as u64;
        let pixels = width * height as u64;
        let destination = match output {
            Output::Raw => 0,
            Output::Interleaved => pixels * count as u64 * 2,
            Output::Bytes(format, dither) => {
                let conversion = width * count as u64 * 2;
                let gray = if format == PixelFormat::Rgb565 && dither {
                    width
                } else {
                    0
                };
                pixels * format.bytes_per_pixel() as u64 + conversion + gray
            }
        };
        Ok(Self {
            columns,
            rows,
            mcu_height,
            lookahead,
            planes,
            bytes: sample_count * 2 + destination,
        })
    }
}

pub(crate) fn byte_decode_memory(
    frame: &FrameHeader,
    format: PixelFormat,
    dither: bool,
) -> Result<u64> {
    Ok(Layout::new(frame, Output::Bytes(format, dither))?.bytes)
}

impl<'a> Scan<'a> {
    fn new(
        data: &'a [u8],
        metadata: &'a JpegMetadata,
        limits: &DecodeLimits,
        output: Output,
    ) -> Result<Self> {
        let frame = &metadata.frame;
        let width = frame.width as usize;
        // Never feed another coding process or a partial scan into the
        // sequential Huffman reader. This also covers Decoder's byte output.
        if metadata.is_arithmetic {
            return Err(JpegError::Unsupported("12-bit arithmetic JPEG".into()));
        }
        if frame.is_progressive {
            return Err(JpegError::Unsupported("12-bit progressive JPEG".into()));
        }
        if metadata.scans.len() != 1 || metadata.scan.components.len() != frame.components.len() {
            return Err(JpegError::Unsupported("12-bit multi-scan JPEG".into()));
        }
        let mut quant = [None; MAX_COMPONENTS];
        for (i, c) in frame.components.iter().enumerate() {
            let index = usize::from(c.quant_table_index);
            quant[i] =
                Some(metadata.quant_tables[index].as_ref().ok_or_else(|| {
                    JpegError::CorruptData(format!("missing quant table {index}"))
                })?);
        }

        huffman::check_dc_tables(&metadata.scan, &metadata.dc_huffman_tables, false)?;
        let mut components =
            try_with_capacity(metadata.scan.components.len(), "12-bit scan components")?;
        for sc in &metadata.scan.components {
            let di = usize::from(sc.dc_table_index);
            let ai = usize::from(sc.ac_table_index);
            let dc = metadata.dc_huffman_tables[di]
                .as_deref()
                .ok_or_else(|| JpegError::CorruptData(format!("missing DC table {di}")))?;
            let ac = metadata.ac_huffman_tables[ai]
                .as_deref()
                .ok_or_else(|| JpegError::CorruptData(format!("missing AC table {ai}")))?;
            let frame_index = frame
                .components
                .iter()
                .position(|c| c.id == sc.component_id)
                .ok_or_else(|| {
                    JpegError::CorruptData(format!(
                        "scan references unknown component id {}",
                        sc.component_id
                    ))
                })?;
            let quant = quant[frame_index].ok_or_else(|| {
                JpegError::CorruptData(format!("missing quant table for component {frame_index}"))
            })?;
            components.push(Component {
                frame_index,
                dc,
                ac,
                quant,
            });
        }
        let Layout {
            columns,
            rows,
            mcu_height,
            lookahead,
            mut planes,
            bytes,
        } = Layout::new(frame, output)?;
        limits.check_memory(bytes)?;
        for plane in &mut planes {
            let len = checked_span(&[plane.stride, plane.rows], "12-bit plane")?;
            plane.samples = try_filled_vec(len, 0i16, "12-bit plane")?;
            if plane.h_expand != 1 || plane.v_expand != 1 {
                plane.expanded = try_filled_vec(width, 0i16, "12-bit upsampling row")?;
            }
        }
        Ok(Self {
            columns,
            rows,
            mcu_height,
            lookahead,
            components,
            planes,
            bits: BitReader::new(&data[metadata.entropy_data_offset..]),
            previous_dc: [0; MAX_COMPONENTS],
            restart_interval: u32::from(metadata.restart_interval),
        })
    }

    fn decode_row(
        &mut self,
        row: usize,
        lenient: bool,
        warnings: &mut Vec<DecodeWarning>,
    ) -> Result<()> {
        // At most 8192 x 8192 MCUs. A u16 counter would wrap at 2048 x 2048.
        for column in 0..self.columns {
            let index = row * self.columns + column;
            if self.restart_interval != 0
                && index != 0
                && (index as u32).is_multiple_of(self.restart_interval)
            {
                self.bits.reset();
                self.previous_dc.fill(0);
            }
            let short = self.bits.insufficient_data();
            for c in &self.components {
                let plane = &mut self.planes[c.frame_index];
                let dc = &mut self.previous_dc[c.frame_index];
                let first_row = row * plane.v_blocks * 8 % plane.rows;
                for v in 0..plane.v_blocks {
                    for h in 0..plane.h_blocks {
                        let mut block = [0i16; 64];
                        if !short {
                            let diff = huffman::decode_dc_coefficient(&mut self.bits, c.dc)
                                .map_err(|e| short_segment_error(&self.bits, e))?;
                            // Even a run of maximum differences across every MCU fits i64.
                            *dc += i64::from(diff);
                            block[0] = (*dc).clamp(-32768, 32767) as i16;
                            huffman::decode_ac_coefficients(&mut self.bits, c.ac, &mut block)
                                .map_err(|e| short_segment_error(&self.bits, e))?;
                        }
                        for (coefficient, &factor) in block.iter_mut().zip(&c.quant.values) {
                            *coefficient = (i32::from(*coefficient) * i32::from(factor))
                                .clamp(-32768, 32767)
                                as i16;
                        }
                        let samples = idct::idct_8x8_12bit(&block);
                        // Each plane holds complete iMCU rows. A block cannot
                        // straddle the end of the rotating storage.
                        let x = (column * plane.h_blocks + h) * 8;
                        let y = first_row + v * 8;
                        let base = y * plane.stride + x;
                        for (r, src) in samples.chunks_exact(8).enumerate() {
                            let start = base + r * plane.stride;
                            let dst = &mut plane.samples[start..start + 8];
                            for (out, &value) in dst.iter_mut().zip(src) {
                                *out = (i32::from(value) + 2048).clamp(0, 4095) as i16;
                            }
                        }
                    }
                }
            }
            check_segment_end(
                &self.bits,
                short,
                lenient,
                index,
                self.rows * self.columns,
                warnings,
            )?;
        }
        Ok(())
    }
}

impl Plane {
    /// Like jdsample.c, clamp the filter at the last real sample. Samples
    /// past it in the last MCU are padding and can hold different values.
    fn row(&mut self, y: usize, width: usize, height: usize) -> &[i16] {
        let src_y = y / self.v_expand;
        let src_w = width.div_ceil(self.h_expand);
        let line = |index: usize| {
            let start = index % self.rows * self.stride;
            &self.samples[start..start + src_w]
        };
        let current = line(src_y);
        if self.h_expand == 1 && self.v_expand == 1 {
            return current;
        }
        let dst = &mut self.expanded;
        match (self.h_expand, self.v_expand) {
            (2, 1) if src_w > 2 => {
                horizontal::<false>(current, current, dst);
            }
            (1, 2) | (2, 2) if self.h_expand == 1 || src_w > 2 => {
                let vertical_rows = height.div_ceil(2);
                let other = if y & 1 == 0 {
                    if src_y == 0 {
                        0
                    } else {
                        src_y - 1
                    }
                } else {
                    (src_y + 1).min(vertical_rows - 1)
                };
                let far = line(other);
                if self.h_expand == 2 {
                    horizontal::<true>(current, far, dst);
                } else {
                    let bias = 1 + (y & 1) as i16;
                    for ((out, &a), &b) in dst.iter_mut().zip(current).zip(far) {
                        *out = (3 * a + b + bias) >> 2;
                    }
                }
            }
            _ => {
                for (group, &value) in dst.chunks_mut(self.h_expand).zip(current) {
                    group.fill(value);
                }
            }
        }
        dst
    }
}

/// jdsample.c h2v1 and h2v2 use different ordered rounding. Keep the
/// vertical blend unrounded until the horizontal step (one shift per output).
fn horizontal<const VERTICAL: bool>(near: &[i16], far: &[i16], dst: &mut [i16]) {
    let column = |x: usize| {
        if VERTICAL {
            i32::from(near[x]) * 3 + i32::from(far[x])
        } else {
            i32::from(near[x])
        }
    };
    let (left, right, shift) = if VERTICAL { (8, 7, 4) } else { (1, 2, 2) };
    let last = near.len() - 1;
    let mut current = column(0);
    let mut previous = current;
    let (pairs, tail) = dst.split_at_mut(2 * last);
    for (x, two) in pairs.chunks_exact_mut(2).enumerate() {
        let next = column(x + 1);
        two[0] = ((3 * current + previous + left) >> shift) as i16;
        two[1] = ((3 * current + next + right) >> shift) as i16;
        previous = current;
        current = next;
    }
    tail[0] = ((3 * current + previous + left) >> shift) as i16;
    if tail.len() == 2 {
        tail[1] = ((4 * current + right) >> shift) as i16;
    }
}

/// jdcolor.c uses 16 fractional bits and a single rounding step per channel.
#[inline]
fn rgb(y: i16, cb: i16, cr: i16) -> [i16; 3] {
    let cb = i32::from(cb) - 2048;
    let cr = i32::from(cr) - 2048;
    let channel = |delta: i32| (i32::from(y) + ((delta + 32768) >> 16)).clamp(0, 4095) as i16;
    [
        channel(91881 * cr),
        channel(-22554 * cb - 46802 * cr),
        channel(116130 * cb),
    ]
}

fn output_row(
    planes: &mut [Plane],
    color: ColorSpace,
    y: usize,
    width: usize,
    height: usize,
    output: &mut [i16],
) {
    match (color, planes) {
        (ColorSpace::YCbCr, [luma, cb, cr]) => {
            let values = output
                .chunks_exact_mut(3)
                .zip(luma.row(y, width, height))
                .zip(cb.row(y, width, height))
                .zip(cr.row(y, width, height));
            for (((dst, &yy), &cb), &cr) in values {
                dst.copy_from_slice(&rgb(yy, cb, cr));
            }
        }
        (ColorSpace::Ycck, [luma, cb, cr, k]) => {
            let values = output
                .chunks_exact_mut(4)
                .zip(luma.row(y, width, height))
                .zip(cb.row(y, width, height))
                .zip(cr.row(y, width, height))
                .zip(k.row(y, width, height));
            for ((((dst, &yy), &cb), &cr), &black) in values {
                let [r, g, b] = rgb(yy, cb, cr);
                dst.copy_from_slice(&[4095 - r, 4095 - g, 4095 - b, black]);
            }
        }
        (_, [gray]) => output.copy_from_slice(gray.row(y, width, height)),
        (_, channels) => {
            let count = channels.len();
            for (c, plane) in channels.iter_mut().enumerate() {
                for (dst, &sample) in output[c..]
                    .iter_mut()
                    .step_by(count)
                    .zip(plane.row(y, width, height))
                {
                    *dst = sample;
                }
            }
        }
    }
}

fn convert_rows(
    scan: &mut Scan<'_>,
    metadata: &JpegMetadata,
    lenient: bool,
    warnings: &mut Vec<DecodeWarning>,
    mut emit: impl FnMut(&mut [Plane], ColorSpace, usize),
) -> Result<()> {
    let frame = &metadata.frame;
    let num_components = frame.components.len();
    let height = frame.height as usize;
    let ids = match frame.components.as_slice() {
        [a, b, c] => [a.id, b.id, c.id],
        _ => [0; 3],
    };
    let color = ColorSpace::classify_source(
        num_components,
        metadata.saw_jfif_marker_at_first_sos,
        metadata.adobe_transform_at_first_sos,
        &ids,
        frame.is_lossless,
    );
    let mut next = 0;
    for row in 0..scan.rows {
        scan.decode_row(row, lenient, warnings)?;
        // Vertical triangle filtering needs the next chroma sample for the
        // final output row of a group. Defer that row until its neighbor is
        // available. At the bottom of the image the edge sample is repeated.
        let end = if row + 1 == scan.rows {
            height
        } else {
            (row + 1) * scan.mcu_height - scan.lookahead
        };
        for y in next..end {
            emit(&mut scan.planes, color, y);
        }
        next = end;
    }
    Ok(())
}

pub(crate) fn interleaved(
    data: &[u8],
    limits: &DecodeLimits,
    lenient: bool,
    warnings: &mut Vec<DecodeWarning>,
) -> Result<Image12> {
    let metadata = header(data, limits, Output::Interleaved)?;
    let frame = &metadata.frame;
    let width = frame.width as usize;
    let height = frame.height as usize;
    let num_components = frame.components.len();
    let mut scan = Scan::new(data, &metadata, limits, Output::Interleaved)?;
    let samples = checked_span(&[width, height, num_components], "12-bit samples")?;
    let mut pixels = try_filled_vec(samples, 0i16, "12-bit samples")?;
    let stride = width * num_components;
    convert_rows(
        &mut scan,
        &metadata,
        lenient,
        warnings,
        |planes, color, y| {
            let out = &mut pixels[y * stride..(y + 1) * stride];
            output_row(planes, color, y, width, height, out);
        },
    )?;
    Ok(Image12 {
        data: pixels,
        width,
        height,
        num_components,
    })
}

pub(crate) fn scanlines(data: &[u8], requested: usize) -> Result<Vec<Vec<i16>>> {
    let limits = DecodeLimits::default();
    let metadata = header(data, &limits, Output::Interleaved)?;
    let frame = &metadata.frame;
    let width = usize::from(frame.width);
    let height = usize::from(frame.height);
    let count = requested.min(height);
    let stride = width * frame.components.len();
    let mut scan = Scan::new(data, &metadata, &limits, Output::Interleaved)?;
    let mut rows = try_with_capacity(count, "high-precision scanlines")?;
    for _ in 0..count {
        rows.push(try_filled_vec(stride, 0i16, "high-precision scanline")?);
    }
    // Still validate the entire scan, even when requesting zero rows.
    convert_rows(
        &mut scan,
        &metadata,
        false,
        &mut Vec::new(),
        |planes, color, y| {
            if let Some(out) = rows.get_mut(y) {
                output_row(planes, color, y, width, height, out);
            }
        },
    )?;
    Ok(rows)
}

pub(crate) fn raw(
    data: &[u8],
    limits: &DecodeLimits,
    lenient: bool,
    warnings: &mut Vec<DecodeWarning>,
) -> Result<RawImage12> {
    let metadata = header(data, limits, Output::Raw)?;
    let mut scan = Scan::new(data, &metadata, limits, Output::Raw)?;
    for row in 0..scan.rows {
        scan.decode_row(row, lenient, warnings)?;
    }
    let num_components = scan.planes.len();
    let mut planes = try_with_capacity(num_components, "12-bit raw planes")?;
    let mut plane_widths = try_with_capacity(num_components, "12-bit raw widths")?;
    let mut plane_heights = try_with_capacity(num_components, "12-bit raw heights")?;
    for plane in scan.planes {
        plane_widths.push(plane.stride);
        plane_heights.push(plane.rows);
        planes.push(plane.samples);
    }
    Ok(RawImage12 {
        planes,
        plane_widths,
        plane_heights,
        width: metadata.frame.width as usize,
        height: metadata.frame.height as usize,
        num_components,
    })
}

/// Use the existing marker parse so the caller's scan cap and table
/// snapshots apply to the entire decode.
#[allow(clippy::too_many_arguments)]
pub(crate) fn downscale<B: core::ops::DerefMut<Target = [u8]>>(
    data: &[u8],
    metadata: &JpegMetadata,
    limits: &DecodeLimits,
    format: PixelFormat,
    dither: bool,
    lenient: bool,
    warnings: &mut Vec<DecodeWarning>,
    destination: impl FnOnce() -> Result<B>,
) -> Result<B> {
    let frame = &metadata.frame;
    let width = frame.width as usize;
    let height = frame.height as usize;
    let count = frame.components.len();
    let bpp = format.bytes_per_pixel();
    let mode = Output::Bytes(format, dither);
    let mut scan = Scan::new(data, metadata, limits, mode)?;
    // Validate the scan and its tables before requesting the full image.
    let mut output = destination()?;
    let mut samples = try_filled_vec(width * count, 0i16, "12-bit conversion row")?;
    let mut gray = if dither && format == PixelFormat::Rgb565 {
        try_filled_vec(width, 0u8, "12-bit dithering row")?
    } else {
        Vec::new()
    };
    let scale = |v: i16| (v as u32 * 255 / 4095) as u8;
    convert_rows(
        &mut scan,
        metadata,
        lenient,
        warnings,
        |planes, color, y| {
            output_row(planes, color, y, width, height, &mut samples);
            let row = &mut output[y * width * bpp..(y + 1) * width * bpp];
            match (count, format) {
                (1, PixelFormat::Grayscale) | (3, PixelFormat::Rgb) => {
                    for (dst, &value) in row.iter_mut().zip(&samples) {
                        *dst = scale(value);
                    }
                }
                (1, PixelFormat::Rgb565) if dither => {
                    for (dst, &value) in gray.iter_mut().zip(&samples) {
                        *dst = scale(value);
                    }
                    super::color::gray_to_rgb565_dithered_row(&gray, row, width, y);
                }
                (1, PixelFormat::Rgb565) => {
                    for (dst, &value) in row.chunks_exact_mut(2).zip(&samples) {
                        let v = u16::from(scale(value));
                        let packed = ((v >> 3) << 11) | ((v >> 2) << 5) | (v >> 3);
                        dst.copy_from_slice(&packed.to_le_bytes());
                    }
                }
                (3, PixelFormat::Grayscale) => {
                    for (dst, rgb) in row.iter_mut().zip(samples.chunks_exact(3)) {
                        let r = u32::from(scale(rgb[0]));
                        let g = u32::from(scale(rgb[1]));
                        let b = u32::from(scale(rgb[2]));
                        *dst = ((r * 77 + g * 150 + b * 29) >> 8) as u8;
                    }
                }
                _ => {
                    let r = format.red_offset().expect("validated RGB layout");
                    let g = format.green_offset().expect("validated RGB layout");
                    let b = format.blue_offset().expect("validated RGB layout");
                    for (dst, src) in row.chunks_exact_mut(bpp).zip(samples.chunks_exact(count)) {
                        if count == 1 {
                            dst.fill(scale(src[0]));
                        } else {
                            dst[r] = scale(src[0]);
                            dst[g] = scale(src[1]);
                            dst[b] = scale(src[2]);
                        }
                        if bpp == 4 {
                            dst[6 - r - g - b] = 255;
                        }
                    }
                }
            }
        },
    )?;
    Ok(output)
}

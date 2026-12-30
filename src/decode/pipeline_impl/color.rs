use super::{Decoder, Image};
use crate::common::error::{DecodeWarning, JpegError, Result};
use crate::common::try_alloc::{
    try_clone_opt, try_clone_opt_string, try_clone_saved_markers, try_filled_vec, try_reserved_vec,
    try_zeroed_bytes,
};
use crate::common::types::{ColorSpace, DctMethod, FrameHeader, PixelFormat};
use crate::decode::{idct_extended, idct_scaled};
use crate::simd::{half_chroma_scratch_len, HalfChromaRow};
use alloc::{borrow::Cow, format, string::String, vec::Vec};

/// Pack the merged kernels' RGB rows in little-endian RGB565. Keeping
/// the triplet stride constant lets LLVM use interleaved loads and stores.
pub(super) fn pack_merged_rgb565(rgb: &[u8], out: &mut [u8]) {
    debug_assert_eq!(rgb.len() * 2, out.len() * 3);
    let pixels = (rgb.len() / 3).min(out.len() / 2);
    for i in 0..pixels {
        let r = rgb[3 * i];
        let g = rgb[3 * i + 1];
        let b = rgb[3 * i + 2];
        out[2 * i] = ((g << 3) & 0xe0) | (b >> 3);
        out[2 * i + 1] = (r & 0xf8) | (g >> 5);
    }
}

/// Rows to upsample and convert in one pass, for 4:2:2 and 4:2:0. The
/// slices start at the first row and the left crop edge, in a whole plane or
/// in one iMCU strip.
pub(super) struct MergedRows<'p> {
    pub(super) luma: &'p [u8],
    pub(super) luma_stride: usize,
    pub(super) cb: &'p [u8],
    pub(super) cr: &'p [u8],
    pub(super) chroma_stride: usize,
    /// Luma rows for each chroma row: 1 (H2V1) or 2 (H2V2).
    pub(super) v_factor: usize,
}

/// One nearest-neighbor chroma plane, already offset to the left crop edge.
/// Unscaled rows borrow the input. Horizontal expansion needs at most one
/// row of scratch, which can be reused across vertically repeated rows.
pub(super) struct NearestRows<'a> {
    plane: &'a [u8],
    stride: usize,
    width: usize,
    h: usize,
    v: usize,
    previous: Option<usize>,
    scratch: Vec<u8>,
}

impl<'a> NearestRows<'a> {
    pub(super) fn new(
        plane: &'a [u8],
        stride: usize,
        width: usize,
        h: usize,
        v: usize,
    ) -> Result<Self> {
        // Width is ceil(output width / h). The last group can extend
        // past the crop by up to h - 1 pixels, still inside the MCU row.
        let scratch = if h == 1 {
            Vec::new()
        } else {
            try_zeroed_bytes(width * h, "nearest chroma row")?
        };
        Ok(Self {
            plane,
            stride,
            width,
            h,
            v,
            previous: None,
            scratch,
        })
    }

    #[inline]
    pub(super) fn row(&mut self, y: usize) -> &[u8] {
        let src_y = y / self.v;
        let start = src_y * self.stride;
        let src = &self.plane[start..start + self.width];
        if self.h == 1 {
            return src;
        }
        if self.previous != Some(src_y) {
            expand_nearest_row(src, &mut self.scratch, self.h);
            self.previous = Some(src_y);
        }
        &self.scratch
    }
}

/// Expand one chroma row. Give the compiler fixed-width stores for
/// common sampling ratios instead of a dynamic fill per source sample.
#[inline]
pub(super) fn expand_nearest_row(input: &[u8], output: &mut [u8], factor: usize) {
    let output = &mut output[..input.len() * factor];
    match factor {
        0 => {}
        1 => output.copy_from_slice(input),
        2 => {
            for (&sample, pair) in input.iter().zip(output.chunks_exact_mut(2)) {
                pair.copy_from_slice(&[sample; 2]);
            }
        }
        3 => {
            for (&sample, triple) in input.iter().zip(output.chunks_exact_mut(3)) {
                triple.copy_from_slice(&[sample; 3]);
            }
        }
        4 => {
            for (&sample, quad) in input.iter().zip(output.chunks_exact_mut(4)) {
                quad.copy_from_slice(&[sample; 4]);
            }
        }
        _ => {
            for (&sample, group) in input.iter().zip(output.chunks_exact_mut(factor)) {
                group.fill(sample);
            }
        }
    }
}

/// Generic nearest-neighbor upsampling for arbitrary h/v factor combinations.
///
/// Handles non-standard sampling factors like 3x2, 3x1, 1x3, 4x2 that lack
/// dedicated optimized paths. Each input sample is replicated h_factor times
/// horizontally and v_factor times vertically.
pub(crate) fn upsample_generic_nearest(
    input: &[u8],
    in_width: usize,
    in_height: usize,
    output: &mut [u8],
    out_stride: usize,
    h_factor: usize,
    v_factor: usize,
) {
    for y in 0..in_height {
        let in_row: &[u8] = &input[y * in_width..y * in_width + in_width];
        // Build one upsampled row (horizontal replication)
        let out_y_base: usize = y * v_factor;
        let first_out_row: usize = out_y_base * out_stride;
        expand_nearest_row(in_row, &mut output[first_out_row..], h_factor);
        // Replicate the row vertically
        for dy in 1..v_factor {
            let src_start: usize = first_out_row;
            let dst_start: usize = (out_y_base + dy) * out_stride;
            let copy_len: usize = in_width * h_factor;
            output.copy_within(src_start..src_start + copy_len, dst_start);
        }
    }
}

/// Dispatch fancy_h2v2_row to NEON, AVX2, SSE2, or scalar based on CPU
/// features.
#[inline]
pub(super) fn fancy_h2v2_row_dispatch(
    cur: &[u8],
    neighbor: &[u8],
    output: &mut [u8],
    in_width: usize,
) {
    // The row-at-a-time 4:2:0 output paths (the fused upsample + color
    // convert in `output.rs`, and the strided one) come through here, so
    // without this arm aarch64 ran them on the scalar filter (P4-285).
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    {
        return crate::simd::aarch64::upsample::neon_fancy_h2v2_row(
            cur, neighbor, output, in_width,
        );
    }

    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    {
        if crate::cpu_has!("avx2") {
            return crate::simd::x86_64::avx2_upsample::avx2_fancy_h2v2_row(
                cur, neighbor, output, in_width,
            );
        }
        if crate::cpu_has!("sse2") {
            return crate::simd::x86_64::upsample::sse2_fancy_h2v2_row(
                cur, neighbor, output, in_width,
            );
        }
    }

    #[allow(unreachable_code)]
    crate::decode::upsample::fancy_h2v2_row(cur, neighbor, output, in_width);
}

/// Converts rows whose chroma has half the columns of luma (4:2:0 and 4:2:2),
/// with fancy upsampling: in one pass where there is a kernel for that, else by
/// upsampling a row of each plane first.
pub(super) struct HalfChromaRows<'s> {
    format: PixelFormat,
    kernel: Option<HalfChromaRow>,
    /// The kernel's scratch memory; empty without one.
    sums: Vec<i16>,
    /// A row of each plane as wide as luma; empty with a kernel.
    cb: &'s mut [u8],
    cr: &'s mut [u8],
}

impl<'s> HalfChromaRows<'s> {
    /// The bytes of `upsampled` that `new` asks for: two rows of `full_width`
    /// samples, or none where a kernel does without them.
    ///
    /// The caller owns them, so that a decode that needs other rows as well
    /// allocates once.
    pub(super) fn upsampled_len(
        decoder: &Decoder<'_>,
        format: PixelFormat,
        full_width: usize,
    ) -> Result<usize> {
        match (decoder.routines.half_chroma_row)(format) {
            Some(_) => Ok(0),
            None => crate::common::layout::checked_span(&[full_width, 2], "upsample row scratch"),
        }
    }

    /// For rows of `columns` chroma samples.
    pub(super) fn new(
        decoder: &Decoder<'_>,
        format: PixelFormat,
        columns: usize,
        upsampled: &'s mut [u8],
    ) -> Result<Self> {
        let kernel: Option<HalfChromaRow> = (decoder.routines.half_chroma_row)(format);
        let words: usize = kernel.map_or(0, |_| half_chroma_scratch_len(columns));
        let (cb, cr): (&mut [u8], &mut [u8]) = upsampled.split_at_mut(upsampled.len() / 2);
        Ok(Self {
            format,
            kernel,
            sums: try_filled_vec(words, 0i16, "upsample row scratch")?,
            cb,
            cr,
        })
    }

    /// Converts row `row_index` of the output, which has `y.len()` pixels.
    /// `near` and `far` are the nearest and the second nearest rows of Cb and
    /// Cr; 4:2:2 has no second nearest row.
    #[inline]
    pub(super) fn convert(
        &mut self,
        decoder: &Decoder<'_>,
        y: &[u8],
        near: [&[u8]; 2],
        far: Option<[&[u8]; 2]>,
        out: &mut [u8],
        row_index: usize,
    ) {
        if let Some(kernel) = self.kernel {
            return kernel(y, near, far, &mut self.sums, out);
        }
        let columns: usize = near[0].len();
        if let Some(far) = far {
            fancy_h2v2_row_dispatch(near[0], far[0], self.cb, columns);
            fancy_h2v2_row_dispatch(near[1], far[1], self.cr, columns);
        } else {
            decoder.fancy_upsample_h2v1(near[0], columns, self.cb);
            decoder.fancy_upsample_h2v1(near[1], columns, self.cr);
        }
        decoder.color_convert_row(self.format, y, self.cb, self.cr, out, y.len(), row_index);
    }
}

/// Run `fancy_h2v2_row_dispatch` (NEON, AVX2, SSE2, or scalar) on each row of a strided plane.
#[inline]
pub(super) fn fancy_h2v2_strided_dispatch(
    input: &[u8],
    in_width: usize,
    in_stride: usize,
    in_height: usize,
    output: &mut [u8],
    out_width: usize,
) {
    for y in 0..in_height {
        let cur_row: &[u8] = &input[y * in_stride..y * in_stride + in_width];
        let above: &[u8] = if y > 0 {
            &input[(y - 1) * in_stride..(y - 1) * in_stride + in_width]
        } else {
            cur_row
        };
        let below: &[u8] = if y + 1 < in_height {
            &input[(y + 1) * in_stride..(y + 1) * in_stride + in_width]
        } else {
            cur_row
        };

        for (v, neighbor) in [(0, above), (1, below)] {
            let out_y: usize = y * 2 + v;
            let out_row: &mut [u8] = &mut output[out_y * out_width..];
            fancy_h2v2_row_dispatch(cur_row, neighbor, out_row, in_width);
        }
    }
}

/// libjpeg's 2:1 fancy filters on an input two samples wide, where only the
/// first- and last-column cases of `h2v1_fancy_upsample` /
/// `h2v2_fancy_upsample` run (`jdsample.c`). Only a crop reaches them: at a
/// component's own width of two samples `jinit_upsampler` picks the box
/// filter, and the shared row kernels encode that choice, but a
/// `jpeg_crop_scanline` that narrows a wider component to two samples keeps
/// the fancy filter unless it re-initialises the upsampler (P4-244). `vertical_factor` is 1 (h2v1) or 2 (h2v2,
/// whose top and bottom rows take themselves as the outer neighbour, as
/// libjpeg's replicated context rows do).
fn fancy_upsample_two_columns(
    input: &[u8],
    in_height: usize,
    vertical_factor: usize,
    output: &mut [u8],
    out_stride: usize,
) {
    for y in 0..in_height {
        let cur: &[u8] = &input[y * 2..y * 2 + 2];
        if vertical_factor == 1 {
            let (left, right) = (u16::from(cur[0]), u16::from(cur[1]));
            output[y * out_stride..y * out_stride + 4].copy_from_slice(&[
                cur[0],
                ((left * 3 + right + 2) >> 2) as u8,
                ((right * 3 + left + 1) >> 2) as u8,
                cur[1],
            ]);
            continue;
        }
        let above: &[u8] = if y > 0 {
            &input[(y - 1) * 2..y * 2]
        } else {
            cur
        };
        let below: &[u8] = if y + 1 < in_height {
            &input[(y + 1) * 2..(y + 2) * 2]
        } else {
            cur
        };
        for (v, neighbor) in [(0, above), (1, below)] {
            let left: i32 = i32::from(cur[0]) * 3 + i32::from(neighbor[0]);
            let right: i32 = i32::from(cur[1]) * 3 + i32::from(neighbor[1]);
            let out_y: usize = y * 2 + v;
            output[out_y * out_stride..out_y * out_stride + 4].copy_from_slice(&[
                ((left * 4 + 8) >> 4) as u8,
                ((left * 3 + right + 7) >> 4) as u8,
                ((right * 3 + left + 8) >> 4) as u8,
                ((right * 4 + 7) >> 4) as u8,
            ]);
        }
    }
}

/// The output columns a decode emits: `width` columns starting at `x`, out of
/// `uncropped_width`. `x` lies on an iMCU column boundary, as
/// `jpeg_crop_scanline` aligns it; an uncropped decode is `x = 0` with
/// `width == uncropped_width` and `reinit_upsampler == false`.
#[derive(Debug, Clone, Copy)]
pub(super) struct UpsampleWindow {
    pub(super) x: usize,
    pub(super) width: usize,
    pub(super) uncropped_width: usize,
    /// The crop re-initialised libjpeg's upsampler, so every component picks
    /// box or fancy from its cropped width rather than its uncropped one —
    /// see [`Decoder::crop_reinitialises_upsampler`].
    pub(super) reinit_upsampler: bool,
}

// Count layout work on this test thread, independent of the machine's speed.
#[cfg(all(test, feature = "std"))]
std::thread_local! {
    static IDCT_SPAN_CALCULATIONS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Destination geometry shared by every block in a component plane.
/// Keep the fields private so the span always describes this size and stride.
#[derive(Clone, Copy)]
pub(super) struct IdctLayout {
    size: usize,
    stride: usize,
    span: usize,
}

#[cold]
fn invalid_idct_destination() -> JpegError {
    JpegError::CorruptData(String::from("IDCT block does not fit its component plane"))
}

impl IdctLayout {
    #[inline]
    pub(super) fn new(size: usize, stride: usize) -> Result<Self> {
        if !(1..=16).contains(&size) || stride < size {
            return Err(invalid_idct_destination());
        }
        #[cfg(all(test, feature = "std"))]
        IDCT_SPAN_CALCULATIONS.set(IDCT_SPAN_CALCULATIONS.get() + 1);
        let span = (size - 1)
            .checked_mul(stride)
            .and_then(|bytes| bytes.checked_add(size))
            .ok_or_else(invalid_idct_destination)?;
        Ok(Self { size, stride, span })
    }

    /// The block coordinates are in the padded grid whose plane allocation
    /// passed `checked_span`. The final slice is still checked on every write.
    #[inline]
    pub(super) fn offset(&self, block_x: usize, block_y: usize) -> usize {
        (block_y * self.stride + block_x) * self.size
    }
}

impl<'a> Decoder<'a> {
    /// Whether a full-size decode with these factors uses the merged kernels:
    /// on request, or for `fast_upsample`, whose nearest-neighbor chroma they
    /// produce as well. They write RGB, and RGB565 without dithering.
    pub(super) fn uses_merged_rows(
        &self,
        format: PixelFormat,
        h_factor: usize,
        v_factor: usize,
    ) -> bool {
        (self.merged_upsample || self.fast_upsample)
            && (format == PixelFormat::Rgb || (format == PixelFormat::Rgb565 && !self.dither_565))
            && h_factor == 2
            && matches!(v_factor, 1 | 2)
    }

    /// The RGB rows `merge_rows` packs from. Only RGB565 needs them, and at
    /// most two at a time.
    pub(super) fn merged_scratch(
        format: PixelFormat,
        width: usize,
        rows: usize,
    ) -> Result<Vec<u8>> {
        if format != PixelFormat::Rgb565 {
            return Ok(Vec::new());
        }
        let bytes =
            crate::common::layout::checked_span(&[width, 3, rows], "merged RGB565 source rows")?;
        try_zeroed_bytes(bytes, "merged RGB565 source rows")
    }

    /// Upsample and convert `rows` rows of `width` pixels into `out`.
    pub(super) fn merge_rows(
        &self,
        src: &MergedRows<'_>,
        rows: usize,
        width: usize,
        format: PixelFormat,
        scratch: &mut [u8],
        out: &mut [u8],
    ) {
        let packed = format == PixelFormat::Rgb565;
        let stride = width * format.bytes_per_pixel();
        let rgb_stride = width * 3;
        // Respect the scalar override captured at construction,
        // including on the automatic fast-upsampling route.
        let merge_one = if self.force_scalar {
            crate::decode::merged_upsample::merged_h2v1_ycbcr_to_rgb
        } else {
            Self::merged_h2v1
        };
        let merge_two = if self.force_scalar {
            crate::decode::merged_upsample::merged_h2v2_ycbcr_to_rgb
        } else {
            Self::merged_h2v2
        };
        for y in (0..rows).step_by(src.v_factor) {
            let count = src.v_factor.min(rows - y);
            let dst = &mut out[y * stride..(y + count) * stride];
            let rgb = if packed {
                &mut scratch[..count * rgb_stride]
            } else {
                &mut *dst
            };
            let luma = &src.luma[y * src.luma_stride..];
            let chroma = y / src.v_factor * src.chroma_stride;
            let (cb, cr) = (&src.cb[chroma..], &src.cr[chroma..]);
            if count == 2 {
                let (top, bottom) = rgb.split_at_mut(rgb_stride);
                merge_two(luma, &luma[src.luma_stride..], cb, cr, top, bottom, width);
            } else {
                // Also handles the last row of an odd-height H2V2 image.
                merge_one(luma, cb, cr, rgb, width);
            }
            if packed {
                pack_merged_rgb565(&scratch[..count * rgb_stride], dst);
            }
        }
    }

    /// Select the IDCT function based on the configured DCT method.
    #[inline(always)]
    pub(super) fn idct_fn(&self) -> fn(&[i16; 64], &[u16; 64], &mut [u8; 64]) {
        match self.dct_method {
            DctMethod::IsFast => self.routines.idct_ifast,
            DctMethod::Float => self.routines.idct_float,
            DctMethod::IsLow => self.routines.idct_islow,
        }
    }

    /// IDCT one block into `plane`. The top-left sample is at `offset` and
    /// rows are `stride` apart. Baseline scans reuse the same checked layout
    /// for every block of a component. Other paths construct it here.
    #[inline(always)]
    pub(super) fn idct_block_into(
        &self,
        coeffs: &[i16; 64],
        quant: &[u16; 64],
        plane: &mut [u8],
        offset: usize,
        stride: usize,
        block_size: usize,
    ) -> Result<()> {
        let layout = IdctLayout::new(block_size, stride)?;
        self.idct_block_with_layout(coeffs, quant, plane, offset, &layout, false)
    }

    /// What all samples of a block are whose only coefficient is `dc`. `None`
    /// if they are perhaps not all the same.
    #[inline(always)]
    fn sample_of_lone_dc(&self, dc: i16, quant: u16) -> Option<u8> {
        // With no AC, the first pass gives 4 * DC and the second gives
        // (4 * DC + 16) >> 5, exactly the 1x1 result. Keep extreme inputs on
        // their original kernels because the SIMD first pass can wrap in
        // 16-bit lanes (#793).
        let dc: i32 = i32::from(dc) * i32::from(quant);
        if !matches!(self.dct_method, DctMethod::IsLow) || !(-1024..=1023).contains(&dc) {
            return None;
        }
        Some((((dc + 4) >> 3) + 128).min(255) as u8)
    }

    /// [`Self::sample_of_lone_dc`] for the fast method and blocks of `size` by
    /// `size`. Out of line, and only functions out of line ask for it, so that
    /// the default method keeps its small loops.
    #[cold]
    #[inline(never)]
    fn fast_sample_of_lone_dc(&self, dc: i16, quant: u16, size: usize) -> Option<u8> {
        if !matches!(self.dct_method, DctMethod::IsFast) || size != 8 {
            return None;
        }
        // Both passes of the fast method hand on the product, of which 16 bits
        // count. Beyond this range the scalar kernel wraps and the others
        // saturate.
        let sample: i16 = dc.wrapping_mul((quant << 2) as i16) >> 5;
        let sample: Option<i16> = (-512..=511).contains(&sample).then_some(sample);
        sample.map(|sample| (sample.clamp(-128, 127) + 128) as u8)
    }

    /// [`Self::idct_block_with_layout`] for a block whose only coefficient is
    /// `dc`.
    #[inline(always)]
    pub(super) fn idct_dc_with_layout(
        &self,
        dc: i16,
        quant: &[u16; 64],
        plane: &mut [u8],
        offset: usize,
        layout: &IdctLayout,
    ) -> Result<()> {
        if layout.size == 8 {
            if let Some(value) = self.sample_of_lone_dc(dc, quant[0]) {
                return fill_8x8(plane, offset, layout.stride, value);
            }
        }
        self.idct_lone_dc(dc, quant, plane, offset, layout)
    }

    /// [`Self::idct_dc_with_layout`] for blocks side by side, whose first rows
    /// of samples together are `samples`.
    #[inline(never)]
    pub(super) fn idct_repeated_dc(
        &self,
        dc: i16,
        quant: &[u16; 64],
        plane: &mut [u8],
        samples: core::ops::Range<usize>,
        layout: &IdctLayout,
    ) -> Result<()> {
        let sample: Option<u8> = self
            .sample_of_lone_dc(dc, quant[0])
            .or_else(|| self.fast_sample_of_lone_dc(dc, quant[0], layout.size));
        if let Some(value) = sample {
            for row in 0..layout.size {
                let begin: usize = row * layout.stride;
                plane
                    .get_mut(begin + samples.start..begin + samples.end)
                    .ok_or_else(invalid_idct_destination)?
                    .fill(value);
            }
            return Ok(());
        }
        for offset in samples.step_by(layout.size) {
            self.idct_lone_dc(dc, quant, plane, offset, layout)?;
        }
        Ok(())
    }

    /// [`Self::idct_dc_with_layout`] for other sizes and transforms and for
    /// extreme values.
    #[inline(never)]
    fn idct_lone_dc(
        &self,
        dc: i16,
        quant: &[u16; 64],
        plane: &mut [u8],
        offset: usize,
        layout: &IdctLayout,
    ) -> Result<()> {
        if let Some(value) = self.fast_sample_of_lone_dc(dc, quant[0], layout.size) {
            return fill_8x8(plane, offset, layout.stride, value);
        }
        let mut coeffs: [i16; 64] = [0; 64];
        coeffs[0] = dc;
        self.idct_block_with_layout(&coeffs, quant, plane, offset, layout, true)
    }

    /// Every write fits in the checked span of `(size - 1) * stride + size`
    /// bytes. The 8x8 SIMD kernels also guard their own raw stores.
    /// `dc_only` is true only when the entropy decoder proved all AC terms
    /// are zero and the integer IDCT can be considered for a uniform fill.
    #[inline(always)]
    pub(super) fn idct_block_with_layout(
        &self,
        coeffs: &[i16; 64],
        quant: &[u16; 64],
        plane: &mut [u8],
        offset: usize,
        layout: &IdctLayout,
        dc_only: bool,
    ) -> Result<()> {
        let IdctLayout {
            size: n,
            stride,
            span,
        } = *layout;
        let dst = offset
            .checked_add(span)
            .and_then(|end| plane.get_mut(offset..end))
            .ok_or_else(invalid_idct_destination)?;
        if n == 1 {
            dst[0] = idct_scaled::idct_1x1(coeffs, quant);
            return Ok(());
        }
        if dc_only && n <= 8 {
            if let Some(value) = self.sample_of_lone_dc(coeffs[0], quant[0]) {
                match n {
                    2 => copy_block_rows::<2>(dst, stride, &[value; 4]),
                    4 => copy_block_rows::<4>(dst, stride, &[value; 16]),
                    8 => copy_block_rows::<8>(dst, stride, &[value; 64]),
                    _ => {
                        for row in dst.chunks_mut(stride) {
                            row[..n].fill(value);
                        }
                    }
                }
                return Ok(());
            }
        }
        if n == 8 {
            if matches!(self.dct_method, DctMethod::IsLow)
                && crate::simd::idct_islow_8x8_strided(coeffs, quant, dst, stride)
            {
                return Ok(());
            }
            if cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
                self.idct_8x8_otherwise(coeffs, quant, dst, stride);
            } else {
                // No strided kernel (wasm32): the common size there, so kept
                // inline.
                self.idct_8x8_through_stack(coeffs, quant, dst, stride);
            }
            return Ok(());
        }
        // libjpeg's standard reduced scales (1/2, 1/4, 1/8) are the ones
        // scaled decodes most often use; their blocks are a few samples, so
        // keep their kernels inline. The remaining nonuniform blocks at
        // other scales still use the out-of-line kernels (P4-275).
        match n {
            4 => {
                if crate::simd::idct_4x4_strided(coeffs, quant, dst, stride) {
                    return Ok(());
                }
                let mut block: [u8; 16] = [0u8; 16];
                idct_scaled::idct_4x4(coeffs, quant, &mut block);
                copy_block_rows::<4>(dst, stride, &block);
                Ok(())
            }
            2 => {
                if crate::simd::idct_2x2_strided(coeffs, quant, dst, stride) {
                    return Ok(());
                }
                let mut block: [u8; 4] = [0u8; 4];
                idct_scaled::idct_2x2(coeffs, quant, &mut block);
                copy_block_rows::<2>(dst, stride, &block);
                Ok(())
            }
            _ => self.idct_block_through_stack(coeffs, quant, dst, stride, n),
        }
    }

    /// An 8x8 block of the fast or the float method, or of any without vector
    /// code. Out of line, so that the loops of the accurate method stay small.
    #[inline(never)]
    fn idct_8x8_otherwise(
        &self,
        coeffs: &[i16; 64],
        quant: &[u16; 64],
        dst: &mut [u8],
        stride: usize,
    ) {
        let is_done: bool = matches!(self.dct_method, DctMethod::IsFast)
            && !self.force_scalar
            && crate::simd::idct_ifast_8x8_strided(coeffs, quant, dst, stride);
        if !is_done {
            self.idct_8x8_through_stack(coeffs, quant, dst, stride);
        }
    }

    #[inline(always)]
    fn idct_8x8_through_stack(
        &self,
        coeffs: &[i16; 64],
        quant: &[u16; 64],
        dst: &mut [u8],
        stride: usize,
    ) {
        let mut block: [u8; 64] = [0u8; 64];
        (self.idct_fn())(coeffs, quant, &mut block);
        copy_block_rows::<8>(dst, stride, &block);
    }

    /// `idct_block_with_layout` handles sizes 8, 4, 2 and 1 directly.
    /// For the remaining scaled sizes, the safe fixed-size kernel writes a
    /// stack block, copied out row by row through `dst` (which holds the block's
    /// span), as the former raw-pointer `idct_{N}x{N}_strided` wrappers did
    /// internally. Each arm's block is exactly `n * n` samples, so a small
    /// IDCT does not zero-fill more stack than it writes.
    ///
    /// Kept out of line so the twelve-arm match is not inlined into each of
    /// the decode loops using `idct_block_with_layout`.
    #[inline(never)]
    fn idct_block_through_stack(
        &self,
        coeffs: &[i16; 64],
        quant: &[u16; 64],
        dst: &mut [u8],
        stride: usize,
        n: usize,
    ) -> Result<()> {
        macro_rules! via_block {
            ($n:literal, |$out:ident| $write:expr) => {{
                let mut $out: [u8; $n * $n] = [0u8; $n * $n];
                $write;
                copy_block_rows::<$n>(dst, stride, &$out);
            }};
        }
        match n {
            16 => via_block!(16, |out| idct_extended::idct_16x16(coeffs, quant, &mut out)),
            15 => via_block!(15, |out| idct_extended::idct_15x15(coeffs, quant, &mut out)),
            14 => via_block!(14, |out| idct_extended::idct_14x14(coeffs, quant, &mut out)),
            13 => via_block!(13, |out| idct_extended::idct_13x13(coeffs, quant, &mut out)),
            12 => via_block!(12, |out| idct_extended::idct_12x12(coeffs, quant, &mut out)),
            11 => via_block!(11, |out| idct_extended::idct_11x11(coeffs, quant, &mut out)),
            10 => via_block!(10, |out| idct_extended::idct_10x10(coeffs, quant, &mut out)),
            9 => via_block!(9, |out| idct_extended::idct_9x9(coeffs, quant, &mut out)),
            7 => via_block!(7, |out| idct_extended::idct_7x7(coeffs, quant, &mut out)),
            6 => via_block!(6, |out| idct_extended::idct_6x6(coeffs, quant, &mut out)),
            5 => via_block!(5, |out| idct_extended::idct_5x5(coeffs, quant, &mut out)),
            3 => via_block!(3, |out| idct_extended::idct_3x3(coeffs, quant, &mut out)),
            // `idct_block_with_layout` handles 8, 4, 2 and 1, and
            // `IdctLayout` refuses sizes outside 1..=16.
            _ => {
                return Err(JpegError::CorruptData(format!(
                    "IDCT block size {n} has no kernel"
                )))
            }
        }
        Ok(())
    }

    /// Compute per-component IDCT block size for scaled decode.
    ///
    /// Matches C libjpeg-turbo's `jpeg_calc_output_dimensions` (jdmaster.c):
    /// chroma components get a larger IDCT to absorb subsampling factors,
    /// eliminating spatial upsampling. For example, 4:2:0 at 1/2 scale uses
    /// 4x4 IDCT for Y but 8x8 IDCT for Cb/Cr, so all planes end up the same
    /// pixel dimensions — no upsample needed.
    pub(super) fn compute_comp_block_size(
        min_block_size: usize,
        max_h: usize,
        max_v: usize,
        h_samp: usize,
        v_samp: usize,
    ) -> usize {
        let mut ssize: usize = min_block_size;
        while ssize < 8
            && (max_h * min_block_size).is_multiple_of(h_samp * ssize * 2)
            && (max_v * min_block_size).is_multiple_of(v_samp * ssize * 2)
        {
            ssize *= 2;
        }
        ssize
    }

    /// Compute per-component block sizes for all components in a frame.
    /// Returns a fixed-size array (frame components are capped at 4 by
    /// `read_sof`); only the first `components.len()` entries are
    /// meaningful. Fixed-size to keep small-image decode allocation-free
    /// here (issue #351).
    pub(super) fn compute_all_comp_block_sizes(
        min_block_size: usize,
        max_h: usize,
        max_v: usize,
        frame: &FrameHeader,
    ) -> [usize; 4] {
        let mut sizes = [min_block_size; 4];
        for (size, comp) in sizes.iter_mut().zip(frame.components.iter()) {
            *size = Self::compute_comp_block_size(
                min_block_size,
                max_h,
                max_v,
                comp.horizontal_sampling as usize,
                comp.vertical_sampling as usize,
            );
        }
        sizes
    }

    #[inline(always)]
    pub(super) fn ycbcr_to_rgb_row(
        &self,
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        out: &mut [u8],
        width: usize,
    ) {
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        {
            return crate::simd::aarch64::color::neon_ycbcr_to_rgb_row(y, cb, cr, out, width);
        }

        #[allow(unreachable_code)]
        (self.routines.ycbcr_to_rgb_row)(y, cb, cr, out, width)
    }

    #[inline(always)]
    fn ycbcr_to_rgba_row<const SIMD: bool>(
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        out: &mut [u8],
        width: usize,
    ) {
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        if SIMD {
            return crate::simd::aarch64::color::neon_ycbcr_to_rgba_row(y, cb, cr, out, width);
        }

        #[cfg(all(target_arch = "x86_64", feature = "simd"))]
        {
            if SIMD && crate::cpu_has!("avx2") {
                return crate::simd::x86_64::avx2_color::avx2_ycbcr_to_rgba_row(
                    y, cb, cr, out, width,
                );
            }
        }

        #[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
        if SIMD {
            return crate::simd::wasm32::color::wasm_ycbcr_to_rgba_row(y, cb, cr, out, width);
        }

        crate::decode::color::ycbcr_to_rgba_row(y, cb, cr, out, width)
    }

    #[inline(always)]
    fn ycbcr_to_bgr_row<const SIMD: bool>(
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        out: &mut [u8],
        width: usize,
    ) {
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        if SIMD {
            return crate::simd::aarch64::color::neon_ycbcr_to_bgr_row(y, cb, cr, out, width);
        }

        #[cfg(all(target_arch = "x86_64", feature = "simd"))]
        {
            if SIMD && crate::cpu_has!("avx2") {
                return crate::simd::x86_64::avx2_color::avx2_ycbcr_to_bgr_row(
                    y, cb, cr, out, width,
                );
            }
        }

        #[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
        if SIMD {
            return crate::simd::wasm32::color::wasm_ycbcr_to_bgr_row(y, cb, cr, out, width);
        }

        crate::decode::color::ycbcr_to_bgr_row(y, cb, cr, out, width)
    }

    #[inline(always)]
    fn ycbcr_to_bgra_row<const SIMD: bool>(
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        out: &mut [u8],
        width: usize,
    ) {
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        if SIMD {
            return crate::simd::aarch64::color::neon_ycbcr_to_bgra_row(y, cb, cr, out, width);
        }

        #[cfg(all(target_arch = "x86_64", feature = "simd"))]
        {
            if SIMD && crate::cpu_has!("avx2") {
                return crate::simd::x86_64::avx2_color::avx2_ycbcr_to_bgra_row(
                    y, cb, cr, out, width,
                );
            }
        }

        #[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
        if SIMD {
            return crate::simd::wasm32::color::wasm_ycbcr_to_bgra_row(y, cb, cr, out, width);
        }

        crate::decode::color::ycbcr_to_bgra_row(y, cb, cr, out, width)
    }

    /// Dispatch color conversion for one row based on the target pixel format.
    /// `row_index` is the output row number, used for ordered dithering in RGB565 mode.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn color_convert_row(
        &self,
        format: PixelFormat,
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        out: &mut [u8],
        width: usize,
        row_index: usize,
    ) {
        if format == PixelFormat::Rgb {
            self.ycbcr_to_rgb_row(y, cb, cr, out, width);
        } else {
            Self::convert_other_packed_row::<true>(
                format,
                y,
                cb,
                cr,
                out,
                width,
                self.dither_565.then_some(row_index),
            );
        }
    }

    // RGB has a separate fast path, including merged upsampling. All other
    // packed layouts share this dispatch with the standalone YUV API.
    #[inline(always)]
    pub(crate) fn convert_other_packed_row<const SIMD: bool>(
        format: PixelFormat,
        y: &[u8],
        cb: &[u8],
        cr: &[u8],
        out: &mut [u8],
        width: usize,
        dither_row: Option<usize>,
    ) {
        match format {
            PixelFormat::Rgba => Self::ycbcr_to_rgba_row::<SIMD>(y, cb, cr, out, width),
            PixelFormat::Bgr => Self::ycbcr_to_bgr_row::<SIMD>(y, cb, cr, out, width),
            PixelFormat::Bgra => Self::ycbcr_to_bgra_row::<SIMD>(y, cb, cr, out, width),
            PixelFormat::Rgbx => {
                #[cfg(all(target_arch = "aarch64", feature = "simd"))]
                if SIMD {
                    return crate::simd::aarch64::color::neon_ycbcr_to_rgbx_row(
                        y, cb, cr, out, width,
                    );
                }

                #[cfg(all(target_arch = "x86_64", feature = "simd"))]
                {
                    if SIMD && crate::cpu_has!("avx2") {
                        return crate::simd::x86_64::avx2_color::avx2_ycbcr_to_rgbx_row(
                            y, cb, cr, out, width,
                        );
                    }
                }
                crate::decode::color::ycbcr_to_generic_4bpp_row(y, cb, cr, out, width, 0, 1, 2, 3)
            }
            PixelFormat::Bgrx => {
                #[cfg(all(target_arch = "aarch64", feature = "simd"))]
                if SIMD {
                    return crate::simd::aarch64::color::neon_ycbcr_to_bgrx_row(
                        y, cb, cr, out, width,
                    );
                }

                #[cfg(all(target_arch = "x86_64", feature = "simd"))]
                {
                    if SIMD && crate::cpu_has!("avx2") {
                        return crate::simd::x86_64::avx2_color::avx2_ycbcr_to_bgrx_row(
                            y, cb, cr, out, width,
                        );
                    }
                }
                crate::decode::color::ycbcr_to_generic_4bpp_row(y, cb, cr, out, width, 2, 1, 0, 3)
            }
            PixelFormat::Xrgb => {
                #[cfg(all(target_arch = "aarch64", feature = "simd"))]
                if SIMD {
                    return crate::simd::aarch64::color::neon_ycbcr_to_xrgb_row(
                        y, cb, cr, out, width,
                    );
                }

                #[cfg(all(target_arch = "x86_64", feature = "simd"))]
                {
                    if SIMD && crate::cpu_has!("avx2") {
                        return crate::simd::x86_64::avx2_color::avx2_ycbcr_to_xrgb_row(
                            y, cb, cr, out, width,
                        );
                    }
                }
                crate::decode::color::ycbcr_to_generic_4bpp_row(y, cb, cr, out, width, 1, 2, 3, 0)
            }
            PixelFormat::Xbgr => {
                #[cfg(all(target_arch = "aarch64", feature = "simd"))]
                if SIMD {
                    return crate::simd::aarch64::color::neon_ycbcr_to_xbgr_row(
                        y, cb, cr, out, width,
                    );
                }

                #[cfg(all(target_arch = "x86_64", feature = "simd"))]
                {
                    if SIMD && crate::cpu_has!("avx2") {
                        return crate::simd::x86_64::avx2_color::avx2_ycbcr_to_xbgr_row(
                            y, cb, cr, out, width,
                        );
                    }
                }
                crate::decode::color::ycbcr_to_generic_4bpp_row(y, cb, cr, out, width, 3, 2, 1, 0)
            }
            PixelFormat::Argb => {
                #[cfg(all(target_arch = "aarch64", feature = "simd"))]
                if SIMD {
                    return crate::simd::aarch64::color::neon_ycbcr_to_argb_row(
                        y, cb, cr, out, width,
                    );
                }

                #[cfg(all(target_arch = "x86_64", feature = "simd"))]
                {
                    if SIMD && crate::cpu_has!("avx2") {
                        return crate::simd::x86_64::avx2_color::avx2_ycbcr_to_argb_row(
                            y, cb, cr, out, width,
                        );
                    }
                }
                crate::decode::color::ycbcr_to_generic_4bpp_row(y, cb, cr, out, width, 1, 2, 3, 0)
            }
            PixelFormat::Abgr => {
                #[cfg(all(target_arch = "aarch64", feature = "simd"))]
                if SIMD {
                    return crate::simd::aarch64::color::neon_ycbcr_to_abgr_row(
                        y, cb, cr, out, width,
                    );
                }

                #[cfg(all(target_arch = "x86_64", feature = "simd"))]
                {
                    if SIMD && crate::cpu_has!("avx2") {
                        return crate::simd::x86_64::avx2_color::avx2_ycbcr_to_abgr_row(
                            y, cb, cr, out, width,
                        );
                    }
                }
                crate::decode::color::ycbcr_to_generic_4bpp_row(y, cb, cr, out, width, 3, 2, 1, 0)
            }
            PixelFormat::Rgb565 => {
                if let Some(row_index) = dither_row {
                    crate::decode::color::ycbcr_to_rgb565_dithered_row(
                        y, cb, cr, out, width, row_index,
                    )
                } else {
                    crate::decode::color::ycbcr_to_rgb565_row(y, cb, cr, out, width)
                }
            }
            PixelFormat::Grayscale | PixelFormat::Cmyk | PixelFormat::Rgb => {
                unreachable!("handled separately")
            }
        }
    }

    /// Merged H2V1 upsample + color convert dispatch.
    #[inline(always)]
    pub(crate) fn merged_h2v1(
        y_row: &[u8],
        cb_row: &[u8],
        cr_row: &[u8],
        rgb_out: &mut [u8],
        width: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", feature = "simd"))]
        {
            if crate::cpu_has!("avx2") {
                crate::simd::x86_64::avx2_merged::avx2_merged_h2v1_ycbcr_to_rgb(
                    y_row, cb_row, cr_row, rgb_out, width,
                );
                return;
            }
        }

        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        {
            crate::simd::aarch64::merged::neon_merged_h2v1_ycbcr_to_rgb(
                y_row, cb_row, cr_row, rgb_out, width,
            );
            return;
        }

        #[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
        {
            return crate::simd::wasm32::merged::wasm_merged_h2v1_ycbcr_to_rgb(
                y_row, cb_row, cr_row, rgb_out, width,
            );
        }

        #[allow(unreachable_code)]
        crate::decode::merged_upsample::merged_h2v1_ycbcr_to_rgb(
            y_row, cb_row, cr_row, rgb_out, width,
        );
    }

    /// Merged H2V2 upsample + color convert dispatch.
    #[inline(always)]
    pub(crate) fn merged_h2v2(
        y_row0: &[u8],
        y_row1: &[u8],
        cb_row: &[u8],
        cr_row: &[u8],
        rgb_out0: &mut [u8],
        rgb_out1: &mut [u8],
        width: usize,
    ) {
        #[cfg(all(target_arch = "x86_64", feature = "simd"))]
        {
            if crate::cpu_has!("avx2") {
                crate::simd::x86_64::avx2_merged::avx2_merged_h2v2_ycbcr_to_rgb(
                    y_row0, y_row1, cb_row, cr_row, rgb_out0, rgb_out1, width,
                );
                return;
            }
        }

        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        {
            crate::simd::aarch64::merged::neon_merged_h2v2_ycbcr_to_rgb(
                y_row0, y_row1, cb_row, cr_row, rgb_out0, rgb_out1, width,
            );
            return;
        }

        #[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
        {
            return crate::simd::wasm32::merged::wasm_merged_h2v2_ycbcr_to_rgb(
                y_row0, y_row1, cb_row, cr_row, rgb_out0, rgb_out1, width,
            );
        }

        #[allow(unreachable_code)]
        crate::decode::merged_upsample::merged_h2v2_ycbcr_to_rgb(
            y_row0, y_row1, cb_row, cr_row, rgb_out0, rgb_out1, width,
        );
    }

    #[inline(always)]
    pub(super) fn fancy_upsample_h2v1(&self, input: &[u8], in_width: usize, output: &mut [u8]) {
        // For in_width <= 2, C's merged path uses box filter (no interpolation).
        // NEON/SIMD paths may not handle this edge case correctly, so use scalar.
        if in_width <= 2 {
            crate::decode::upsample::fancy_h2v1(input, in_width, output, 0);
            return;
        }

        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        {
            return crate::simd::aarch64::upsample::neon_fancy_upsample_h2v1(
                input, in_width, output,
            );
        }

        #[allow(unreachable_code)]
        (self.routines.fancy_upsample_h2v1)(input, in_width, output)
    }

    /// Fancy H2V2 for a tightly packed input plane.
    pub(super) fn fancy_h2v2(
        &self,
        input: &[u8],
        in_width: usize,
        in_height: usize,
        output: &mut [u8],
        out_width: usize,
    ) {
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        {
            return crate::simd::aarch64::upsample::neon_fancy_upsample_h2v2(
                input, in_width, in_height, output, out_width,
            );
        }

        #[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
        {
            return crate::simd::wasm32::upsample::wasm_fancy_upsample_h2v2(
                input, in_width, in_height, output, out_width,
            );
        }

        #[cfg(all(target_arch = "x86_64", feature = "simd"))]
        {
            if crate::cpu_has!("avx2") {
                return crate::simd::x86_64::avx2_upsample::avx2_fancy_upsample_h2v2(
                    input, in_width, in_height, output, out_width,
                );
            }
            if crate::cpu_has!("sse2") {
                return crate::simd::x86_64::upsample::sse2_fancy_upsample_h2v2(
                    input, in_width, in_height, output, out_width,
                );
            }
        }

        // Fused H2V2: vertical + horizontal in one pass using >> 4 arithmetic.
        // Matches C libjpeg-turbo h2v2_fancy_upsample exactly, avoiding
        // double-rounding from the previous two-pass approach.
        #[allow(unreachable_code)]
        {
            crate::decode::upsample::fancy_h2v2(
                input,
                in_width,
                in_height,
                output,
                out_width,
                in_height * 2,
            );
        }
    }

    /// One output row of the vertical-only 2x triangle filter (S440).
    ///
    /// Matches C jdsample.c `h1v2_fancy_upsample`:
    /// `(3*cur + adj + bias) >> 2` with bias 1 for the top row
    /// (adj = above) and bias 2 for the bottom row (adj = below); the
    /// alternating bias avoids a systematic rounding drift. Shared by
    /// the whole-plane `fancy_h1v2` and the row-streaming H1V2 decode
    /// path so the rounding behaviour cannot silently diverge.
    #[inline(always)]
    pub(super) fn fancy_h1v2_row(cur: &[u8], adj: &[u8], out: &mut [u8], width: usize, bias: u16) {
        let columns = cur[..width].iter().zip(&adj[..width]);
        for (out, (&cur, &adj)) in out[..width].iter_mut().zip(columns) {
            *out = ((3 * u16::from(cur) + u16::from(adj) + bias) >> 2) as u8;
        }
    }

    /// Fancy h1v2 upsample: vertical-only 2x (for S440).
    /// Each input row produces two output rows using triangle filter vertically.
    /// Horizontal samples are copied 1:1.
    pub(super) fn fancy_h1v2(
        &self,
        input: &[u8],
        in_width: usize,
        in_height: usize,
        output: &mut [u8],
        out_width: usize,
    ) {
        for y in 0..in_height {
            let cur_row = &input[y * in_width..(y + 1) * in_width];
            let above = if y > 0 {
                &input[(y - 1) * in_width..y * in_width]
            } else {
                cur_row
            };
            let below = if y + 1 < in_height {
                &input[(y + 1) * in_width..(y + 2) * in_width]
            } else {
                cur_row
            };

            let out_y_top = y * 2;
            let out_y_bot = y * 2 + 1;
            // split_at_mut to get non-overlapping mutable slices
            let (top_half, bot_half) = output.split_at_mut(out_y_bot * out_width);
            let out_top = &mut top_half[out_y_top * out_width..out_y_top * out_width + in_width];
            let out_bot = &mut bot_half[..in_width];
            Self::fancy_h1v2_row(cur_row, above, out_top, in_width, 1);
            Self::fancy_h1v2_row(cur_row, below, out_bot, in_width, 2);
        }
    }

    /// Return one decoded component at full output resolution.
    ///
    /// This mirrors `jdsample.c`'s per-component selection: full-size planes
    /// are borrowed, 2:1 ratios use the fancy triangle filters when enabled,
    /// and all other integral ratios use box replication.  The active source
    /// area is repacked first so right-edge MCU padding is never treated as an
    /// image sample by a fancy filter.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn upsample_component_plane<'plane>(
        &self,
        component_plane: &'plane [u8],
        component_index: usize,
        frame: &FrameHeader,
        mcus_x: usize,
        mcus_y: usize,
        comp_block_sizes: &[usize],
        full_width: usize,
        full_height: usize,
        output_width: usize,
        output_height: usize,
        block_size: usize,
    ) -> Result<(Cow<'plane, [u8]>, usize)> {
        self.upsample_component_window(
            component_plane,
            component_index,
            frame,
            mcus_x,
            mcus_y,
            comp_block_sizes,
            full_width,
            full_height,
            UpsampleWindow {
                x: 0,
                width: output_width,
                uncropped_width: output_width,
                reinit_upsampler: false,
            },
            output_height,
            block_size,
        )
    }

    /// [`Self::upsample_component_plane`] over the output columns a
    /// horizontally cropped decode emits, upsampled as libjpeg upsamples them
    /// (P4-244).
    ///
    /// `jpeg_crop_scanline` (`jdapistd.c`) narrows every component's
    /// `downsampled_width` to the iMCU-aligned crop, so to the upsampler the
    /// crop *is* the image: the fancy filters replicate the edge sample at
    /// both crop edges instead of reading the real neighbours outside it. The
    /// box-or-fancy choice for a 2:1 component (fancy only above two input
    /// samples) is made from its uncropped width, unless the crop
    /// re-initialised the upsampler (`window.reinit_upsampler`), in which case
    /// it is made from the cropped width.
    ///
    /// Column 0 of the returned plane is output column `window.x`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn upsample_component_window<'plane>(
        &self,
        component_plane: &'plane [u8],
        component_index: usize,
        frame: &FrameHeader,
        mcus_x: usize,
        mcus_y: usize,
        comp_block_sizes: &[usize],
        full_width: usize,
        full_height: usize,
        window: UpsampleWindow,
        output_height: usize,
        block_size: usize,
    ) -> Result<(Cow<'plane, [u8]>, usize)> {
        let component = frame.components.get(component_index).ok_or_else(|| {
            JpegError::CorruptData(format!(
                "missing component {component_index} for colorspace conversion"
            ))
        })?;
        let component_block_size = *comp_block_sizes.get(component_index).ok_or_else(|| {
            JpegError::CorruptData(format!(
                "missing IDCT block size for component {component_index}"
            ))
        })?;
        let component_width =
            mcus_x * component.horizontal_sampling as usize * component_block_size;
        let component_height = mcus_y * component.vertical_sampling as usize * component_block_size;
        let required_len = component_width
            .checked_mul(component_height)
            .ok_or_else(|| {
                JpegError::CorruptData(format!(
                    "component {component_index} plane dimensions overflow"
                ))
            })?;
        if component_width == 0 || component_height == 0 || component_plane.len() < required_len {
            return Err(JpegError::CorruptData(format!(
                "invalid component {component_index} plane: {} bytes for {component_width}x{component_height}",
                component_plane.len()
            )));
        }
        if !full_width.is_multiple_of(component_width)
            || !full_height.is_multiple_of(component_height)
        {
            return Err(JpegError::CorruptData(format!(
                "non-integral upsample ratio for component {component_index}: \
                 {component_width}x{component_height} -> {full_width}x{full_height}"
            )));
        }
        let horizontal_factor = full_width / component_width;
        let vertical_factor = full_height / component_height;
        if horizontal_factor == 0 || vertical_factor == 0 {
            return Err(JpegError::CorruptData(format!(
                "zero upsample factor for component {component_index}"
            )));
        }
        if horizontal_factor == 1 && vertical_factor == 1 {
            if window.x.saturating_add(window.width) > component_width {
                return Err(JpegError::CorruptData(format!(
                    "component {component_index} output columns {}+{} exceed its plane width {component_width}",
                    window.x, window.width
                )));
            }
            return Ok((Cow::Borrowed(&component_plane[window.x..]), component_width));
        }
        if !window.x.is_multiple_of(horizontal_factor) {
            return Err(JpegError::CorruptData(format!(
                "crop offset {} is not on a component {component_index} sample boundary",
                window.x
            )));
        }

        let source_x: usize = window.x / horizontal_factor;
        let active_width: usize = window.width.div_ceil(horizontal_factor);
        let active_height: usize = output_height.div_ceil(vertical_factor);
        if source_x.saturating_add(active_width) > component_width
            || active_height > component_height
        {
            return Err(JpegError::CorruptData(format!(
                "component {component_index} active area exceeds its plane: \
                 active={active_width}x{active_height} at x={source_x}, \
                 plane={component_width}x{component_height}"
            )));
        }
        let mut active: Vec<u8> =
            try_reserved_vec(active_width * active_height, "active component area")?;
        for row in 0..active_height {
            let start = row * component_width + source_x;
            active.extend_from_slice(&component_plane[start..start + active_width]);
        }

        let full_len = crate::common::layout::checked_span(
            &[full_width, full_height],
            "upsampled component plane",
        )?;
        let mut full: Vec<u8> = try_zeroed_bytes(full_len, "upsampled component plane")?;
        // C disables fancy upsampling for a 1x1 scaled IDCT, and for the
        // horizontal 2:1 kernels when the input is at most two pixels wide
        // (`jinit_upsampler`). That choice sees the uncropped width unless the
        // crop re-ran `jinit_upsampler` with the cropped widths.
        let fancy_input_width: usize = if window.reinit_upsampler {
            active_width
        } else {
            window.uncropped_width.div_ceil(horizontal_factor)
        };
        let horizontal_fancy_too_narrow: bool = horizontal_factor == 2 && fancy_input_width <= 2;
        let use_box_filter = self.fast_upsample || block_size == 1 || horizontal_fancy_too_narrow;
        if use_box_filter {
            upsample_generic_nearest(
                &active,
                active_width,
                active_height,
                &mut full,
                full_width,
                horizontal_factor,
                vertical_factor,
            );
        } else if horizontal_factor == 2 && active_width == 2 && vertical_factor <= 2 {
            fancy_upsample_two_columns(
                &active,
                active_height,
                vertical_factor,
                &mut full,
                full_width,
            );
        } else if horizontal_factor == 2 && vertical_factor == 1 {
            for row in 0..active_height {
                self.fancy_upsample_h2v1(
                    &active[row * active_width..(row + 1) * active_width],
                    active_width,
                    &mut full[row * full_width..(row + 1) * full_width],
                );
            }
        } else if horizontal_factor == 2 && vertical_factor == 2 {
            self.fancy_h2v2(&active, active_width, active_height, &mut full, full_width);
        } else if horizontal_factor == 1 && vertical_factor == 2 {
            self.fancy_h1v2(&active, active_width, active_height, &mut full, full_width);
        } else {
            upsample_generic_nearest(
                &active,
                active_width,
                active_height,
                &mut full,
                full_width,
                horizontal_factor,
                vertical_factor,
            );
        }

        Ok((Cow::Owned(full), full_width))
    }

    /// Produce grayscale output through the same two conversions as
    /// libjpeg-turbo's `jdcolor.c`: YCbCr/gray copies the fully upsampled
    /// component 0, while JCS_RGB applies the fixed-point RGB→Y matrix after
    /// all three component planes have been upsampled.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_grayscale_override(
        &self,
        component_planes: &[Vec<u8>],
        frame: &FrameHeader,
        out_width: usize,
        out_height: usize,
        uncropped_out_width: usize,
        full_width: usize,
        full_height: usize,
        mcus_x: usize,
        mcus_y: usize,
        block_size: usize,
        comp_block_sizes: &[usize],
        crop_x: Option<usize>,
        icc_profile: Option<Vec<u8>>,
        exif_data: Option<Vec<u8>>,
        warnings: Vec<DecodeWarning>,
    ) -> Result<Image> {
        let jpeg_color_space = self.detect_color_space();
        let (required_components, geometry_components): (usize, usize) = match jpeg_color_space {
            ColorSpace::Grayscale if frame.components.len() == 1 => (1, 1),
            ColorSpace::YCbCr if frame.components.len() == 3 => (1, 3),
            ColorSpace::Rgb if frame.components.len() == 3 => (3, 3),
            other => {
                return Err(JpegError::Unsupported(format!(
                    "cannot convert {other:?} JPEG with {} components to grayscale (C: JERR_CONVERSION_NOTIMPL)",
                    frame.components.len()
                )));
            }
        };
        if comp_block_sizes.len() < geometry_components {
            return Err(JpegError::CorruptData(format!(
                "{jpeg_color_space:?} grayscale conversion needs {geometry_components} component geometries, got {}",
                comp_block_sizes.len()
            )));
        }
        if component_planes.len() < required_components {
            return Err(JpegError::CorruptData(format!(
                "{jpeg_color_space:?} grayscale conversion needs {required_components} components, got {}",
                component_planes.len()
            )));
        }
        // Preserve P4-21's strict contract.  Grayscale needs only component
        // 0, but a strict YCbCr decode still rejects streams where chroma
        // out-samples luma; lenient mode is the opt-in that accepts them.
        if !self.lenient && jpeg_color_space == ColorSpace::YCbCr {
            Self::reject_chroma_outsampling_luma(
                frame,
                mcus_x,
                mcus_y,
                comp_block_sizes,
                "grayscale",
            )?;
        }

        let mut full_planes: Vec<Cow<'_, [u8]>> = Vec::with_capacity(required_components);
        let mut strides: Vec<usize> = Vec::with_capacity(required_components);
        for (component_index, component_plane) in component_planes
            .iter()
            .take(required_components)
            .enumerate()
        {
            let (full_plane, stride) = self.upsample_component_plane(
                component_plane,
                component_index,
                frame,
                mcus_x,
                mcus_y,
                comp_block_sizes,
                full_width,
                full_height,
                uncropped_out_width,
                out_height,
                block_size,
            )?;
            full_planes.push(full_plane);
            strides.push(stride);
        }

        let output_x_offset = crop_x.unwrap_or(0);
        if output_x_offset.saturating_add(out_width) > full_width || out_height > full_height {
            return Err(JpegError::CorruptData(format!(
                "grayscale output region {output_x_offset}+{out_width}x{out_height} exceeds {full_width}x{full_height}"
            )));
        }
        let mut data: Vec<u8> =
            try_reserved_vec(out_width * out_height, "grayscale override output")?;
        if jpeg_color_space == ColorSpace::Rgb {
            for y in 0..out_height {
                let red_row = &full_planes[0][y * strides[0]..];
                let green_row = &full_planes[1][y * strides[1]..];
                let blue_row = &full_planes[2][y * strides[2]..];
                for x in output_x_offset..output_x_offset + out_width {
                    // `jdcolor.c::rgb_gray_convert`: FIX(0.299) * R +
                    // FIX(0.587) * G + FIX(0.114) * B + ONE_HALF, >> 16.
                    let y_sample = (19595 * red_row[x] as u32
                        + 38470 * green_row[x] as u32
                        + 7471 * blue_row[x] as u32
                        + 32768)
                        >> 16;
                    data.push(y_sample as u8);
                }
            }
        } else {
            for y in 0..out_height {
                let row = &full_planes[0][y * strides[0] + output_x_offset
                    ..y * strides[0] + output_x_offset + out_width];
                data.extend_from_slice(row);
            }
        }

        Ok(Image {
            xmp_data: try_clone_opt(&self.metadata.xmp_data, "XMP metadata")?,
            iptc_data: try_clone_opt(&self.metadata.iptc_data, "IPTC metadata")?,
            width: out_width,
            height: out_height,
            pixel_format: PixelFormat::Grayscale,
            precision: 8,
            data,
            icc_profile,
            exif_data,
            comment: try_clone_opt_string(&self.metadata.comment, "COM comment")?,
            density: self.metadata.density,
            saved_markers: try_clone_saved_markers(&self.metadata.saved_markers)?,
            warnings,
        })
    }

    /// P4-21's strict contract for a three-component YCbCr source: refuse a
    /// stream in which a chroma component out-samples luma. Lenient decoding
    /// is the opt-in that accepts such (legal) streams; callers check that.
    /// `conversion` names the requested output in the error message.
    fn reject_chroma_outsampling_luma(
        frame: &FrameHeader,
        mcus_x: usize,
        mcus_y: usize,
        comp_block_sizes: &[usize],
        conversion: &str,
    ) -> Result<()> {
        let component_width = |index: usize| {
            mcus_x * frame.components[index].horizontal_sampling as usize * comp_block_sizes[index]
        };
        let component_height = |index: usize| {
            mcus_y * frame.components[index].vertical_sampling as usize * comp_block_sizes[index]
        };
        let luma_width = component_width(0);
        let luma_height = component_height(0);
        let cb_width = component_width(1);
        let cb_height = component_height(1);
        let cr_width = component_width(2);
        let cr_height = component_height(2);
        if [
            luma_width,
            luma_height,
            cb_width,
            cb_height,
            cr_width,
            cr_height,
        ]
        .contains(&0)
        {
            return Err(JpegError::CorruptData(format!(
                "cannot validate {conversion} sampling factors with zero component geometry"
            )));
        }
        let cb_h_factor = luma_width / cb_width;
        let cb_v_factor = luma_height / cb_height;
        let cr_h_factor = luma_width / cr_width;
        let cr_v_factor = luma_height / cr_height;
        if cb_h_factor == 0 || cb_v_factor == 0 || cr_h_factor == 0 || cr_v_factor == 0 {
            return Err(JpegError::CorruptData(format!(
                "chroma upsample factor zero (a chroma component out-samples luma): \
                 cb={cb_h_factor}x{cb_v_factor} cr={cr_h_factor}x{cr_v_factor}"
            )));
        }
        Ok(())
    }

    /// Whether `jpeg_crop_scanline` would re-initialise libjpeg's upsampler
    /// for this crop: it does when *any* component's `downsampled_width`
    /// falls from at least two samples to fewer (`jdapistd.c`), and
    /// `jinit_upsampler` then re-picks *every* component's method from the
    /// cropped widths. A component's width is the output width divided,
    /// rounding up, by its upsampling ratio, as in
    /// [`Self::upsample_component_window`].
    pub(super) fn crop_reinitialises_upsampler(
        frame: &FrameHeader,
        mcus_x: usize,
        comp_block_sizes: &[usize],
        full_width: usize,
        out_width: usize,
        uncropped_out_width: usize,
    ) -> bool {
        frame
            .components
            .iter()
            .zip(comp_block_sizes)
            .any(|(component, &component_block_size)| {
                let plane_width: usize =
                    mcus_x * component.horizontal_sampling as usize * component_block_size;
                if plane_width == 0 || !full_width.is_multiple_of(plane_width) {
                    return false;
                }
                let ratio: usize = full_width / plane_width;
                ratio != 0
                    && out_width.div_ceil(ratio) < 2
                    && uncropped_out_width.div_ceil(ratio) >= 2
            })
    }

    /// Produce YCbCr output as libjpeg does for `out_color_space =
    /// JCS_YCbCr` (issue #683, P4-244).
    ///
    /// `jdsample.c::jinit_upsampler` picks each component's upsampling
    /// method from the component geometry and `do_fancy_upsampling` alone —
    /// never from the output colour space — so every component is upsampled
    /// exactly as libjpeg upsamples it for RGB output, by
    /// [`Self::upsample_component_window`].
    /// `jdcolor.c` then applies `null_convert`, which interleaves the planes
    /// unchanged. That null conversion is the only one C permits into
    /// `JCS_YCbCr`: any other source colour space is
    /// `JERR_CONVERSION_NOTIMPL`.
    ///
    /// The image keeps the three-sample [`PixelFormat::Rgb`] label, as this
    /// override always has; its samples are Y, Cb, Cr.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_ycbcr_override(
        &self,
        component_planes: &[Vec<u8>],
        frame: &FrameHeader,
        out_width: usize,
        out_height: usize,
        uncropped_out_width: usize,
        full_width: usize,
        full_height: usize,
        mcus_x: usize,
        mcus_y: usize,
        block_size: usize,
        comp_block_sizes: &[usize],
        crop_x: Option<usize>,
        icc_profile: Option<Vec<u8>>,
        exif_data: Option<Vec<u8>>,
        warnings: Vec<DecodeWarning>,
    ) -> Result<Image> {
        let jpeg_color_space: ColorSpace = self.detect_color_space();
        if jpeg_color_space != ColorSpace::YCbCr || frame.components.len() != 3 {
            return Err(JpegError::Unsupported(format!(
                "cannot output YCbCr from a {jpeg_color_space:?} JPEG with {} components (C: JERR_CONVERSION_NOTIMPL)",
                frame.components.len()
            )));
        }
        if comp_block_sizes.len() < 3 || component_planes.len() < 3 {
            return Err(JpegError::CorruptData(format!(
                "YCbCr output needs 3 decoded components, got {} planes and {} geometries",
                component_planes.len(),
                comp_block_sizes.len()
            )));
        }
        if !self.lenient {
            Self::reject_chroma_outsampling_luma(frame, mcus_x, mcus_y, comp_block_sizes, "YCbCr")?;
        }

        let output_x_offset: usize = crop_x.unwrap_or(0);
        if output_x_offset.saturating_add(out_width) > full_width || out_height > full_height {
            return Err(JpegError::CorruptData(format!(
                "YCbCr output region {output_x_offset}+{out_width}x{out_height} exceeds {full_width}x{full_height}"
            )));
        }
        let window: UpsampleWindow = UpsampleWindow {
            x: output_x_offset,
            width: out_width,
            uncropped_width: uncropped_out_width,
            reinit_upsampler: Self::crop_reinitialises_upsampler(
                frame,
                mcus_x,
                comp_block_sizes,
                full_width,
                out_width,
                uncropped_out_width,
            ),
        };
        let mut full_planes: Vec<Cow<'_, [u8]>> = Vec::with_capacity(3);
        let mut strides: Vec<usize> = Vec::with_capacity(3);
        for (component_index, component_plane) in component_planes.iter().take(3).enumerate() {
            let (full_plane, stride) = self.upsample_component_window(
                component_plane,
                component_index,
                frame,
                mcus_x,
                mcus_y,
                comp_block_sizes,
                full_width,
                full_height,
                window,
                out_height,
                block_size,
            )?;
            full_planes.push(full_plane);
            strides.push(stride);
        }

        let row_bytes: usize = out_width.checked_mul(3).ok_or_else(|| {
            JpegError::Unsupported(format!("YCbCr output width {out_width} overflows"))
        })?;
        let total_bytes: usize = row_bytes.checked_mul(out_height).ok_or_else(|| {
            JpegError::Unsupported(format!(
                "YCbCr output {out_width}x{out_height} overflows usize"
            ))
        })?;
        let mut data: Vec<u8> = try_zeroed_bytes(total_bytes, "YCbCr override output")?;
        if row_bytes > 0 {
            for (y, out_row) in data.chunks_exact_mut(row_bytes).enumerate() {
                // Column 0 of each windowed plane is output column `window.x`.
                let source_row = |plane: usize| {
                    let start = y * strides[plane];
                    &full_planes[plane][start..start + out_width]
                };
                let (luma, cb, cr) = (source_row(0), source_row(1), source_row(2));
                for (pixel, ((&y_sample, &cb_sample), &cr_sample)) in
                    out_row.chunks_exact_mut(3).zip(luma.iter().zip(cb).zip(cr))
                {
                    pixel.copy_from_slice(&[y_sample, cb_sample, cr_sample]);
                }
            }
        }

        Ok(Image {
            xmp_data: try_clone_opt(&self.metadata.xmp_data, "XMP metadata")?,
            iptc_data: try_clone_opt(&self.metadata.iptc_data, "IPTC metadata")?,
            width: out_width,
            height: out_height,
            pixel_format: PixelFormat::Rgb,
            precision: 8,
            data,
            icc_profile,
            exif_data,
            comment: try_clone_opt_string(&self.metadata.comment, "COM comment")?,
            density: self.metadata.density,
            saved_markers: try_clone_saved_markers(&self.metadata.saved_markers)?,
            warnings,
        })
    }
}

/// Copy an `N x N` IDCT block, row by row, into `dst`, whose rows are
/// `stride` apart. `dst` spans `(N - 1) * stride + N` bytes.
///
/// `N` is a constant so each row's copy is a fixed-size store the compiler
/// inlines. With the size known only at run time every row was a `memcpy`
/// call; making it constant recovered about 3% of a 1/4-scale decode on
/// x86_64 (P4-275).
#[inline(always)]
fn copy_block_rows<const N: usize>(dst: &mut [u8], stride: usize, block: &[u8]) {
    // The caller sliced `dst` to the block's checked span; these hold by
    // construction and guard a future caller that skips the check.
    debug_assert_eq!(block.len(), N * N);
    debug_assert!(dst.len() >= (N - 1) * stride + N);
    for (row, samples) in block.chunks_exact(N).enumerate() {
        let start: usize = row * stride;
        dst[start..start + N].copy_from_slice(samples);
    }
}

/// Fills the 8 by 8 samples at `offset`.
///
/// One check is enough for all rows. The stride has 32 bits here, so that the
/// compiler sees that no product wraps; the rows are written out, so that it
/// compares each with that check.
#[inline(always)]
fn fill_8x8(plane: &mut [u8], offset: usize, stride: usize, value: u8) -> Result<()> {
    let (Some(dst), Ok(stride)) = (plane.get_mut(offset..), u32::try_from(stride)) else {
        return Err(invalid_idct_destination());
    };
    let stride: usize = stride as usize;
    let len: usize = dst.len();
    if len < 8 || len - 8 < 7 * stride {
        return Err(invalid_idct_destination());
    }
    macro_rules! fill_rows {
        ($($row:literal)*) => {
            $(dst[$row * stride..][..8].copy_from_slice(&[value; 8]);)*
        };
    }
    fill_rows!(0 1 2 3 4 5 6 7);
    Ok(())
}

#[cfg(test)]
mod idct_block_into_tests {
    use super::Decoder;
    use crate::common::error::JpegError;
    use crate::common::types::{DctMethod, PixelFormat, Subsampling};
    use crate::decode::{idct_extended, idct_scaled};
    use alloc::vec;
    use alloc::vec::Vec;

    /// Issue #793: the checked IDCT span is constant for each component.
    /// Recomputing it for every source block is especially costly at 1/8.
    #[cfg(feature = "std")]
    #[test]
    fn baseline_computes_one_idct_span_per_component() {
        use super::IDCT_SPAN_CALCULATIONS;
        use crate::{ScalingFactor, StreamingDecoder};

        let jpeg = include_bytes!("../../../tests/fixtures/red_16x16_444.jpg");
        for denom in [8, 4, 2, 1] {
            let mut decoder = StreamingDecoder::new(jpeg).expect("baseline header");
            decoder.set_output_format(PixelFormat::Rgb);
            decoder.set_scale(ScalingFactor::try_new(1, denom).expect("standard scale"));
            IDCT_SPAN_CALCULATIONS.set(0);
            let image = decoder.decode().expect("baseline RGB");
            // djpeg 3.2.0 -rgb -scale 1/D red_16x16_444.jpg at all four scales.
            assert_eq!(image.data, [254, 0, 0].repeat((16 / denom as usize).pow(2)));
            assert_eq!(IDCT_SPAN_CALCULATIONS.get(), 3, "scale 1/{denom}");
        }
    }

    /// Issue #793: a joint DC + EOB hit has no AC coefficients. Its output,
    /// padding, clipping and rounding must match the ordinary IDCT.
    #[test]
    fn known_dc_only_matches_the_ordinary_idct() {
        let jpeg = decoder_bytes();
        let mut decoder = Decoder::new(&jpeg).expect("header");
        for method in [DctMethod::IsLow, DctMethod::IsFast, DctMethod::Float] {
            decoder.set_dct_method(method);
            for n in 1..=16 {
                // Sample each kind of store under Miri, including a
                // nonstandard size and the above-1 fallback.
                if cfg!(miri) && !matches!(n, 1 | 2 | 4 | 5 | 8 | 9) {
                    continue;
                }
                let stride = n + 3;
                let layout = super::IdctLayout::new(n, stride).unwrap();
                let check = |dc: i16, step: u16| {
                    let mut coeffs = [0i16; 64];
                    coeffs[0] = dc;
                    let quant = [step; 64];
                    let mut expected = [CANARY; 320];
                    decoder
                        .idct_block_into(&coeffs, &quant, &mut expected, 5, stride, n)
                        .unwrap();
                    let mut actual = [CANARY; 320];
                    decoder
                        .idct_block_with_layout(&coeffs, &quant, &mut actual, 5, &layout, true)
                        .unwrap();
                    assert_eq!(actual, expected, "{method:?} {n}x{n} DC={dc} quant={step}");
                };
                for_each_lone_dc(method, check);
            }
        }
    }

    /// Calls `check` with DC values and quantization steps: extreme ones, and
    /// those between which one sample value differs from the next.
    fn for_each_lone_dc(method: DctMethod, check: impl Fn(i16, u16)) {
        let values: [i16; 14] = [
            i16::MIN,
            -1032,
            -1025,
            -1024,
            -1020,
            -5,
            -4,
            -1,
            0,
            4,
            1019,
            1023,
            1024,
            i16::MAX,
        ];
        for &dc in values.iter().step_by(if cfg!(miri) { 5 } else { 1 }) {
            for step in [1, 3, 4, 255, 65535] {
                check(dc, step);
            }
        }
        if method != DctMethod::Float && !cfg!(miri) {
            for dc in -1024..=1023 {
                check(dc, 1);
            }
        }
    }

    /// Blocks that are given by their DC value alone, one by one and side by
    /// side, are those of the ordinary IDCT, and nothing else is touched.
    #[test]
    fn lone_dc_values_match_the_ordinary_idct() {
        let jpeg = decoder_bytes();
        for (method, is_scalar) in [
            (DctMethod::IsLow, false),
            (DctMethod::IsFast, false),
            (DctMethod::IsFast, true),
            (DctMethod::Float, false),
        ] {
            let mut decoder = Decoder::new(&jpeg).expect("header");
            if is_scalar {
                decoder.routines = crate::simd::scalar::routines();
                decoder.force_scalar = true;
            }
            decoder.set_dct_method(method);
            for n in 1..=16 {
                if cfg!(miri) && !matches!(n, 1 | 2 | 5 | 8 | 9) {
                    continue;
                }
                let stride = 3 * n + 2;
                let layout = super::IdctLayout::new(n, stride).unwrap();
                let check = |dc: i16, step: u16| {
                    let mut coeffs = [0i16; 64];
                    coeffs[0] = dc;
                    let quant = [step; 64];
                    let [mut expected, mut single, mut repeated] = [[CANARY; 900]; 3];
                    for offset in [7, 7 + n, 7 + 2 * n] {
                        decoder
                            .idct_block_into(&coeffs, &quant, &mut expected, offset, stride, n)
                            .unwrap();
                        decoder
                            .idct_dc_with_layout(dc, &quant, &mut single, offset, &layout)
                            .unwrap();
                    }
                    decoder
                        .idct_repeated_dc(dc, &quant, &mut repeated, 7..7 + 3 * n, &layout)
                        .unwrap();
                    assert!(
                        single == expected && repeated == expected,
                        "{method:?} {n}x{n} DC={dc} quant={step}"
                    );
                };
                for_each_lone_dc(method, check);

                // One sample too few is an error.
                let mut plane = [CANARY; 900];
                let short = &mut plane[..(n - 1) * stride + n - 1];
                let quant = [1u16; 64];
                assert!(decoder
                    .idct_dc_with_layout(8, &quant, short, 0, &layout)
                    .is_err());
                assert!(decoder
                    .idct_repeated_dc(8, &quant, short, 0..n, &layout)
                    .is_err());
            }
        }
    }

    const CANARY: u8 = 0xA5;

    /// A real decoder (default ISLOW, the build's SIMD routines) to call the
    /// method on; the frame itself is irrelevant.
    fn decoder_bytes() -> Vec<u8> {
        let rgb: Vec<u8> = (0..16 * 16 * 3)
            .map(|i: usize| (i * 7 % 251) as u8)
            .collect();
        crate::api::high_level::compress(&rgb, 16, 16, PixelFormat::Rgb, 90, Subsampling::S444)
            .expect("encode")
    }

    /// The safe fixed-size kernel for `n`, as the reference block.
    fn reference_block(
        decoder: &Decoder<'_>,
        coeffs: &[i16; 64],
        quant: &[u16; 64],
        n: usize,
    ) -> Vec<u8> {
        macro_rules! run {
            ($kernel:path, $len:literal) => {{
                let mut out: [u8; $len] = [0u8; $len];
                $kernel(coeffs, quant, &mut out);
                out.to_vec()
            }};
        }
        match n {
            8 => {
                let mut out: [u8; 64] = [0u8; 64];
                (decoder.idct_fn())(coeffs, quant, &mut out);
                out.to_vec()
            }
            16 => run!(idct_extended::idct_16x16, 256),
            15 => run!(idct_extended::idct_15x15, 225),
            14 => run!(idct_extended::idct_14x14, 196),
            13 => run!(idct_extended::idct_13x13, 169),
            12 => run!(idct_extended::idct_12x12, 144),
            11 => run!(idct_extended::idct_11x11, 121),
            10 => run!(idct_extended::idct_10x10, 100),
            9 => run!(idct_extended::idct_9x9, 81),
            7 => run!(idct_extended::idct_7x7, 49),
            6 => run!(idct_extended::idct_6x6, 36),
            5 => run!(idct_extended::idct_5x5, 25),
            4 => run!(idct_scaled::idct_4x4, 16),
            3 => run!(idct_extended::idct_3x3, 9),
            2 => run!(idct_scaled::idct_2x2, 4),
            _ => vec![idct_scaled::idct_1x1(coeffs, quant)],
        }
    }

    /// Every block size lands its `n` rows of `n` samples at `offset`,
    /// `stride` apart, equal to the safe kernel, and touches nothing else:
    /// for each DCT method (8x8 ISLOW and IFAST pin the strided SIMD kernels
    /// against the safe ones; Float takes the stack block), at the tight
    /// stride `n` and a padded one, each under two canaries so a stray store
    /// of the canary's own value cannot hide.
    #[test]
    fn idct_block_into_writes_each_size_at_its_stride_and_nothing_else() {
        let jpeg: Vec<u8> = decoder_bytes();
        let mut coeffs: [i16; 64] = [0; 64];
        for (i, c) in coeffs.iter_mut().enumerate().take(20) {
            *c = (i as i16 * 37 % 61) - 30;
        }
        coeffs[0] = 120;
        let quant: [u16; 64] = core::array::from_fn(|i: usize| 1 + (i as u16 % 7));
        for method in [DctMethod::IsLow, DctMethod::IsFast, DctMethod::Float] {
            let mut decoder: Decoder<'_> = Decoder::new(&jpeg).expect("header");
            decoder.set_dct_method(method);
            for n in 1..=16usize {
                let expected: Vec<u8> = reference_block(&decoder, &coeffs, &quant, n);
                let cases = [n, n + 5].into_iter().flat_map(|stride: usize| {
                    [0xA5u8, 0x5A]
                        .into_iter()
                        .map(move |canary: u8| (stride, canary))
                });
                for (stride, canary) in cases {
                    let offset: usize = stride + 2;
                    let span: usize = (n - 1) * stride + n;
                    let mut plane: Vec<u8> = vec![canary; offset + span + 4];
                    decoder
                        .idct_block_into(&coeffs, &quant, &mut plane, offset, stride, n)
                        .unwrap_or_else(|e| panic!("{method:?} n={n} stride={stride}: {e}"));
                    for (i, &byte) in plane.iter().enumerate() {
                        let want: u8 = i
                            .checked_sub(offset)
                            .map(|rel| (rel / stride, rel % stride))
                            .filter(|&(row, col)| row < n && col < n)
                            .map_or(canary, |(row, col)| expected[row * n + col]);
                        assert_eq!(
                            byte, want,
                            "{method:?} n={n} stride={stride} canary={canary:#04x} byte {i}"
                        );
                    }
                }
            }
        }
    }

    /// A block one byte too long for its plane, or a stride narrower than
    /// the block, is an error and writes nothing.
    #[test]
    fn idct_block_into_refuses_a_block_that_does_not_fit() {
        let jpeg: Vec<u8> = decoder_bytes();
        let decoder: Decoder<'_> = Decoder::new(&jpeg).expect("header");
        let coeffs: [i16; 64] = [64; 64];
        let quant: [u16; 64] = [1; 64];
        for n in [1usize, 4, 8, 16] {
            let stride: usize = n + 3;
            let span: usize = (n - 1) * stride + n;
            let mut plane: Vec<u8> = vec![CANARY; span - 1];
            // `CorruptData`, not `Unsupported`, which the C ABI reports as
            // `JERR_NOTIMPL`.
            assert!(matches!(
                decoder.idct_block_into(&coeffs, &quant, &mut plane, 0, stride, n),
                Err(JpegError::CorruptData(_))
            ));
            let mut plane2: Vec<u8> = vec![CANARY; span + 10];
            assert!(decoder
                .idct_block_into(&coeffs, &quant, &mut plane2, usize::MAX - 2, stride, n)
                .is_err());
            if n > 1 {
                assert!(decoder
                    .idct_block_into(&coeffs, &quant, &mut plane2, 0, n - 1, n)
                    .is_err());
            }
            assert!(
                plane.iter().chain(&plane2).all(|&b| b == CANARY),
                "n={n} wrote on error"
            );
        }
        let mut plane: Vec<u8> = vec![CANARY; 64];
        assert!(decoder
            .idct_block_into(&coeffs, &quant, &mut plane, 0, 8, 17)
            .is_err());
        assert!(decoder
            .idct_block_into(&coeffs, &quant, &mut plane, 0, 8, 0)
            .is_err());
    }
}

#[cfg(test)]
mod fancy_h2v2_row_dispatch_tests {
    use super::fancy_h2v2_row_dispatch;

    /// P4-285: the row dispatch reaches the NEON kernel on aarch64 and the AVX2
    /// or SSE2 one on x86_64 (wasm32 has no arm, P4-287), whose output must be
    /// the scalar filter's byte for byte, at widths 1-70 (one
    /// and two samples included, which the kernels hand to the scalar path),
    /// and must not write past the `2 * width` samples the scalar filter writes.
    #[test]
    fn the_row_dispatch_matches_the_scalar_filter_at_every_width() {
        let mut seed: u32 = 0x1234_5678;
        let mut next = move || -> u8 {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 24) as u8
        };
        for width in 1..=70usize {
            for _ in 0..8 {
                let cur: Vec<u8> = (0..width).map(|_| next()).collect();
                let neighbor: Vec<u8> = (0..width).map(|_| next()).collect();
                let mut expected: Vec<u8> = vec![0xA5; width * 2 + 16];
                crate::decode::upsample::fancy_h2v2_row(&cur, &neighbor, &mut expected, width);
                let mut actual: Vec<u8> = vec![0xA5; width * 2 + 16];
                fancy_h2v2_row_dispatch(&cur, &neighbor, &mut actual, width);
                assert_eq!(actual, expected, "width {width}");
            }
        }
    }
}

/// Whole decodes with the routines of this CPU against decodes with the scalar
/// ones: the same pixels for every sampling, format, size and crop.
///
/// This holds the rows that upsample and convert in one pass, and their
/// drivers, to upsampling first and converting then. It is no reference of its
/// own for a single kernel: the scalar routines still use this CPU's inverse
/// DCT, 4:2:0 chroma filter and conversion to formats other than RGB.
/// `simd::kernel_bounds_tests` compares each row kernel with scalar code, and
/// `tests/baseline_strip_parity.rs` compares whole images with djpeg.
///
/// Miri builds without the `simd` feature and has nothing to compare.
#[cfg(test)]
#[cfg(feature = "simd")]
mod row_kernel_tests {
    use crate::common::types::{PixelFormat, Subsampling};
    use crate::simd::simd_parity_tests::Mulberry32;
    use crate::{Decoder, Encoder};

    const FORMATS: [PixelFormat; 12] = [
        PixelFormat::Rgb,
        PixelFormat::Bgr,
        PixelFormat::Rgba,
        PixelFormat::Bgra,
        PixelFormat::Rgbx,
        PixelFormat::Bgrx,
        PixelFormat::Argb,
        PixelFormat::Abgr,
        PixelFormat::Xrgb,
        PixelFormat::Xbgr,
        PixelFormat::Rgb565,
        PixelFormat::Grayscale,
    ];

    #[test]
    fn decodes_equal_those_with_the_scalar_routines() {
        let mut rng: Mulberry32 = Mulberry32::new(0xDEC0_0001);
        let mut below = |n: u32| -> usize { (rng.next_u32() % n) as usize };
        for case in 0..1200 {
            let sampling: Subsampling = [
                Subsampling::S420,
                Subsampling::S422,
                Subsampling::S440,
                Subsampling::S444,
            ][below(4)];
            let is_gray: bool = below(6) == 0;
            let (width, height) = (
                1 + below(if case % 8 == 0 { 300 } else { 80 }),
                1 + below(40),
            );
            // Slopes with noise: neighbouring samples differ, so a shifted or a
            // repeated column shows, and the colors leave 0..=255 on both sides.
            let (slope_x, slope_y, noise) = (below(9), below(9), 1 + below(120));
            let channels: usize = if is_gray { 1 } else { 3 };
            let mut pixels: Vec<u8> = Vec::with_capacity(channels * width * height);
            for y in 0..height {
                for x in 0..width {
                    for channel in 0..channels {
                        let v: usize = x * slope_x * (channel + 1) + y * slope_y;
                        pixels.push((v + below(noise as u32)) as u8);
                    }
                }
            }
            let input: PixelFormat = if is_gray {
                PixelFormat::Grayscale
            } else {
                PixelFormat::Rgb
            };
            let is_progressive: bool = below(4) == 0;
            let jpeg: Vec<u8> = Encoder::new(&pixels, width, height, input)
                .quality([60, 85, 95, 100][below(4)])
                .subsampling(sampling)
                .progressive(is_progressive)
                .encode()
                .expect("encode");
            let format: PixelFormat = FORMATS[below(12)];
            let crop: Option<(usize, usize, usize, usize)> = (below(3) == 0).then(|| {
                let (x, y) = (below(width as u32), below(height as u32));
                (
                    x,
                    y,
                    1 + below((width - x) as u32),
                    1 + below((height - y) as u32),
                )
            });
            let is_fast: bool = below(4) == 0;
            let decode = |is_scalar: bool| -> (usize, usize, Vec<u8>) {
                let mut decoder: Decoder<'_> = Decoder::new(&jpeg).expect("header");
                if is_scalar {
                    decoder.routines = crate::simd::scalar::routines();
                    decoder.force_scalar = true;
                }
                decoder.set_output_format(format);
                decoder.set_fast_upsample(is_fast);
                if let Some((x, y, w, h)) = crop {
                    decoder.set_crop_region(x, y, w, h);
                }
                let image = decoder.decode_image().expect("decode");
                (image.width, image.height, image.data)
            };
            let (want, got) = (decode(true), decode(false));
            let first: Option<usize> = want.2.iter().zip(&got.2).position(|(a, b)| a != b);
            assert!(
                want == got,
                "case {case}: {width}x{height} {sampling:?} to {format:?}, gray {is_gray}, \
                 progressive {is_progressive}, fast {is_fast}, crop {crop:?}: byte {first:?} differs"
            );
        }
    }
}

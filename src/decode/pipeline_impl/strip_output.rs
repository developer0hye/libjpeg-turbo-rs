//! Single-pass iMCU-strip baseline pixel decoding (P4-218; pipeline portion of P4-286).
//!
//! Sequential 8-bit single-scan Huffman streams (grayscale and YCbCr) decode
//! one iMCU strip into width-sized scratch buffers and immediately upsample
//! and color-convert its rows into the destination buffer (`OutBuf`), so the
//! working set scales with `O(width * strip_height)` rather than
//! `O(width * height)` and intermediate samples stay hot in L1/L2 cache.
//!
//! For vertical 2x fancy upsampling (`H2V2` 4:2:0 and `H1V2` 4:4:0), the last
//! output row of each interior strip needs the first chroma row of the next
//! strip as its bottom neighbor. Rather than double-buffering an entire strip,
//! we save only three border rows (`saved_last_y`, `saved_last_cb`,
//! `saved_last_cr`) inside a single row arena and emit that single deferred row
//! as soon as the next strip decodes, reusing `saved_last_cb`/`saved_last_cr`
//! as the top neighbor of the next strip's first chroma row.

use super::color::{expand_nearest_row, HalfChromaRows, MergedRows};
use super::output::{pad_alpha_offset, take_out_buf, OutBuf};
use super::raw_strips::{RawStreamState, ResolvedStripTables, StripLayout};
use super::{Decoder, Image};
use crate::api::raw_strips::RawComponentGeometry;
use crate::common::error::{DecodeWarning, Result};
use crate::common::layout::{checked_span, ImageLayout};
use crate::common::try_alloc::{
    try_clone_opt_string, try_clone_saved_markers, try_filled_vec, try_zeroed_bytes,
};
use crate::common::types::{ColorSpace, FrameHeader, PixelFormat};
use alloc::vec::Vec;

/// Bytes of a gray picture's samples that are decoded at a time, at least, if
/// there is memory for them. Starting a strip costs more than the few blocks of
/// a narrow one.
const LEAST_GRAY_PLANE: usize = 4096;

/// Which per-strip upsample + color-convert strategy a 3-component YCbCr
/// baseline stream uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StripColorMode {
    Pass444,
    /// 4:2:2 or 4:2:0 through the merged kernels.
    Merged,
    FancyH2V2,
    FancyH2V1,
    FancyH1V2,
    Nearest {
        cb_hf: usize,
        cb_vf: usize,
        cr_hf: usize,
        cr_vf: usize,
    },
}

/// Immutable per-decode parameters shared by the vertical fancy strip driver
/// (`FancyH2V2` and `FancyH1V2`).
struct VerticalFancyParams {
    out_width: usize,
    out_height: usize,
    row_bytes: usize,
    actual_cb_w: usize,
    actual_cb_h: usize,
    strip_count: usize,
    y_w: usize,
    cb_w: usize,
    cb_rows_per_strip: usize,
    y_off: usize,
    cb_off: usize,
    cr_off: usize,
}

impl VerticalFancyParams {
    /// The luma and chroma samples that wait for the next strip.
    fn border_lens(&self) -> (usize, usize) {
        if self.strip_count > 1 {
            (self.out_width, self.actual_cb_w)
        } else {
            (0, 0)
        }
    }

    /// One allocation for `upsampled_len` bytes and the border rows behind them.
    fn row_arena(&self, upsampled_len: usize) -> Result<Vec<u8>> {
        let what: &'static str = "upsample row scratch";
        let (border_y_len, border_c_len): (usize, usize) = self.border_lens();
        let border_c_bytes: usize = checked_span(&[border_c_len, 2], "strip border chroma rows")?;
        let arena_bytes: usize = upsampled_len
            .checked_add(border_y_len)
            .and_then(|n| n.checked_add(border_c_bytes))
            .ok_or(crate::common::error::JpegError::LimitExceeded {
                what,
                actual: u64::MAX,
                limit: isize::MAX as u64,
            })?;
        try_zeroed_bytes(arena_bytes, what)
    }
}

impl<'a> Decoder<'a> {
    /// Assemble the returned [`Image`] from strip-decoded pixel bytes and the
    /// metadata already extracted by `decode_image_inner`.
    #[allow(clippy::too_many_arguments)]
    fn build_strip_image(
        &self,
        out_width: usize,
        out_height: usize,
        out_format: PixelFormat,
        data: OutBuf<'_>,
        icc_profile: &mut Option<Vec<u8>>,
        exif_data: &mut Option<Vec<u8>>,
        xmp_data: &mut Option<Vec<u8>>,
        iptc_data: &mut Option<Vec<u8>>,
        warnings: Vec<DecodeWarning>,
    ) -> Result<Image> {
        Ok(Image {
            width: out_width,
            height: out_height,
            pixel_format: out_format,
            precision: 8,
            data: data.into_vec(),
            icc_profile: icc_profile.take(),
            exif_data: exif_data.take(),
            xmp_data: xmp_data.take(),
            iptc_data: iptc_data.take(),
            comment: try_clone_opt_string(&self.metadata.comment, "COM comment")?,
            density: self.metadata.density,
            saved_markers: try_clone_saved_markers(&self.metadata.saved_markers)?,
            warnings,
        })
    }

    /// Shared single-pass strip driver for 2x vertical fancy upsampling
    /// (`FancyH2V2` 4:2:0 and `FancyH1V2` 4:4:0).
    ///
    /// `convert_row(y, cur, neighbor, out, out_y)` converts output row `out_y`
    /// from its luma row, the current chroma rows (Cb, Cr) and their vertical
    /// neighbors: those above for the top pixel row of a chroma pair (`out_y`
    /// even), those below for the bottom pixel row. `border` is what
    /// `VerticalFancyParams::row_arena` put behind the upsampled rows.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn decode_vertical_fancy_strips<F>(
        &self,
        state: &mut RawStreamState<'a>,
        comps: &[RawComponentGeometry],
        tables: &ResolvedStripTables<'_>,
        scratch: &mut [Vec<u8>; 3],
        out_bytes: &mut [u8],
        p: &VerticalFancyParams,
        border: &mut [u8],
        mut convert_row: F,
    ) -> Result<()>
    where
        F: FnMut(&[u8], [&[u8]; 2], [&[u8]; 2], &mut [u8], usize),
    {
        let (border_y_len, border_c_len): (usize, usize) = p.border_lens();
        let (saved_last_y, rest): (&mut [u8], &mut [u8]) = border.split_at_mut(border_y_len);
        let (saved_last_cb, saved_last_cr): (&mut [u8], &mut [u8]) =
            rest.split_at_mut(border_c_len);
        let mut deferred_out_y: Option<usize> = None;

        for strip in 0..p.strip_count {
            self.raw_stream_strip_with_tables(state, comps, tables, strip, scratch)?;
            let y_strip: &[u8] = &scratch[0];
            let cb_strip: &[u8] = &scratch[1];
            let cr_strip: &[u8] = &scratch[2];

            // Flush the previous strip's bottom row using row 0 of the new
            // strip as its bottom chroma neighbor. `saved_last_cb` and
            // `saved_last_cr` remain untouched so `cy_in_strip == 0` below
            // can reuse them as its top neighbor.
            if let Some(out_y_bot) = deferred_out_y.take() {
                let cb_below: &[u8] = &cb_strip[p.cb_off..p.cb_off + p.actual_cb_w];
                let cr_below: &[u8] = &cr_strip[p.cr_off..p.cr_off + p.actual_cb_w];
                convert_row(
                    saved_last_y,
                    [saved_last_cb, saved_last_cr],
                    [cb_below, cr_below],
                    &mut out_bytes[out_y_bot * p.row_bytes..][..p.row_bytes],
                    out_y_bot,
                );
            }

            for cy_in_strip in 0..p.cb_rows_per_strip {
                let cy: usize = strip * p.cb_rows_per_strip + cy_in_strip;
                if cy >= p.actual_cb_h {
                    break;
                }
                let cb_cur: &[u8] = &cb_strip[cy_in_strip * p.cb_w + p.cb_off..][..p.actual_cb_w];
                let cr_cur: &[u8] = &cr_strip[cy_in_strip * p.cb_w + p.cr_off..][..p.actual_cb_w];

                let (cb_above, cr_above): (&[u8], &[u8]) = if cy_in_strip > 0 {
                    (
                        &cb_strip[(cy_in_strip - 1) * p.cb_w + p.cb_off..][..p.actual_cb_w],
                        &cr_strip[(cy_in_strip - 1) * p.cb_w + p.cr_off..][..p.actual_cb_w],
                    )
                } else if strip > 0 {
                    (
                        &saved_last_cb[..p.actual_cb_w],
                        &saved_last_cr[..p.actual_cb_w],
                    )
                } else {
                    (cb_cur, cr_cur)
                };

                let out_y_top: usize = cy * 2;
                if out_y_top < p.out_height {
                    convert_row(
                        &y_strip[(cy_in_strip * 2) * p.y_w + p.y_off..][..p.out_width],
                        [cb_cur, cr_cur],
                        [cb_above, cr_above],
                        &mut out_bytes[out_y_top * p.row_bytes..][..p.row_bytes],
                        out_y_top,
                    );
                }

                let out_y_bot: usize = cy * 2 + 1;
                if out_y_bot >= p.out_height {
                    continue;
                }

                let is_last_in_strip: bool = cy_in_strip + 1 == p.cb_rows_per_strip;
                if is_last_in_strip && cy + 1 < p.actual_cb_h {
                    // Bottom neighbor lives in the next strip: save this
                    // strip's border rows and emit once it arrives.
                    saved_last_y.copy_from_slice(
                        &y_strip[(cy_in_strip * 2 + 1) * p.y_w + p.y_off..][..p.out_width],
                    );
                    saved_last_cb.copy_from_slice(cb_cur);
                    saved_last_cr.copy_from_slice(cr_cur);
                    deferred_out_y = Some(out_y_bot);
                } else {
                    let (cb_below, cr_below): (&[u8], &[u8]) = if cy + 1 < p.actual_cb_h {
                        (
                            &cb_strip[(cy_in_strip + 1) * p.cb_w + p.cb_off..][..p.actual_cb_w],
                            &cr_strip[(cy_in_strip + 1) * p.cb_w + p.cr_off..][..p.actual_cb_w],
                        )
                    } else {
                        (cb_cur, cr_cur)
                    };
                    convert_row(
                        &y_strip[(cy_in_strip * 2 + 1) * p.y_w + p.y_off..][..p.out_width],
                        [cb_cur, cr_cur],
                        [cb_below, cr_below],
                        &mut out_bytes[out_y_bot * p.row_bytes..][..p.row_bytes],
                        out_y_bot,
                    );
                }
            }
        }
        debug_assert!(
            deferred_out_y.is_none(),
            "every deferred vertical fancy border row must be flushed by the final strip"
        );
        Ok(())
    }

    /// Attempt single-pass iMCU-strip decoding for 8-bit single-scan baseline
    /// streams (1-component grayscale or 3-component YCbCr without color-space
    /// overrides or vertical cropping).
    ///
    /// Returns `Ok(None)` when the stream or options are outside the strip fast
    /// path, leaving `sink` and metadata options untouched so the caller falls
    /// through to the general pipeline.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_decode_baseline_striped(
        &self,
        sink: &mut Option<&mut [u8]>,
        frame: &FrameHeader,
        block_size: usize,
        icc_profile: &mut Option<Vec<u8>>,
        exif_data: &mut Option<Vec<u8>>,
        xmp_data: &mut Option<Vec<u8>>,
        iptc_data: &mut Option<Vec<u8>>,
    ) -> Result<Option<Image>> {
        // Gate: 8-bit sequential single-scan Huffman, unscaled (1/1), no
        // vertical crop, no prefilled incremental planes, no colorspace
        // override, non-empty dimensions.
        if frame.precision != 8
            || frame.is_lossless
            || frame.is_progressive
            || self.metadata.is_arithmetic
            || self.metadata.scans.len() > 1
            || self.prefilled_baseline_planes.borrow().is_some()
            || self.effective_output_colorspace().is_some()
            || block_size != 8
            || self.crop_y.is_some()
            || self.crop_height.is_some()
        {
            return Ok(None);
        }

        let width: usize = frame.width as usize;
        let height: usize = frame.height as usize;
        if width == 0 || height == 0 {
            return Ok(None);
        }

        let num_components: usize = frame.components.len();
        if num_components != 1
            && !(num_components == 3 && self.detect_color_space() == ColorSpace::YCbCr)
        {
            return Ok(None);
        }

        let layout: StripLayout = self.raw_strip_layout_for_pixel_decode()?;
        let comps: &[RawComponentGeometry] = layout.components();
        let Some(mut state) = self.raw_stream_begin_components(comps, layout.strip_count)? else {
            return Ok(None);
        };
        let tables: ResolvedStripTables<'_> = self.raw_stream_resolve_tables(&state, comps)?;

        // Horizontal crop alignment matching `decode_image_inner` (output.rs).
        let max_h: usize = comps
            .iter()
            .map(|c| c.horizontal_sampling)
            .max()
            .unwrap_or(1);
        let max_v: usize = comps.iter().map(|c| c.vertical_sampling).max().unwrap_or(1);
        let mcus_x: usize = width.div_ceil(max_h * 8);
        let full_width: usize = mcus_x * max_h * 8;
        let scaled_imcu_w: usize = max_h * 8;
        let (aligned_crop_x, out_width): (Option<usize>, usize) =
            if let (Some(cx), Some(cw)) = (self.crop_x, self.crop_width) {
                let aligned_x: usize = (cx / scaled_imcu_w) * scaled_imcu_w;
                if aligned_x >= width {
                    return Ok(None);
                }
                let expanded_w: usize = cw + (cx - aligned_x);
                let avail: usize = width - aligned_x;
                let final_w: usize = expanded_w.min(avail);
                (Some(aligned_x), final_w)
            } else {
                (None, width)
            };
        let out_height: usize = height;
        if out_width == 0 {
            return Ok(None);
        }

        let mut comp_x_offsets: [usize; 4] = [0; 4];
        if let Some(cx) = aligned_crop_x {
            for (off, comp) in comp_x_offsets.iter_mut().zip(comps.iter()) {
                let comp_w: usize = comp.padded_width;
                if comp_w == 0 {
                    return Ok(None);
                }
                let last_col: usize = comp_w - 1;
                let offset: u64 = cx as u64 * comp_w as u64 / full_width as u64;
                *off = (offset as usize).min(last_col);
            }
        }

        if num_components == 1 {
            let out_format: PixelFormat = self.output_format.unwrap_or(PixelFormat::Grayscale);
            let bpp: usize = out_format.bytes_per_pixel();
            let out_layout: ImageLayout =
                ImageLayout::packed(out_width, out_height, bpp, "decode output buffer")?;
            let row_bytes: usize = out_layout.row_bytes();
            let data_size: usize = out_layout.packed_bytes();
            let mut data: OutBuf<'_> = take_out_buf(sink, data_size)?;
            let comp: &RawComponentGeometry = &comps[0];
            let stride: usize = comp.padded_width;
            let rows_per_strip: usize = comp.rows_per_strip;
            let strip_bytes: usize = stride * rows_per_strip;
            let x_off: usize = comp_x_offsets[0];
            let pad_off: Option<usize> = pad_alpha_offset(out_format);

            if out_format == PixelFormat::Grayscale && x_off == 0 && stride == out_width {
                // Direct-into-output fast path: the full strips decode
                // straight into `data` with zero strip allocation and zero
                // copy; only a partial bottom strip needs a scratch buffer.
                let full: usize = out_height / rows_per_strip;
                let (whole, tail) = data.split_at_mut(full * strip_bytes);
                self.raw_stream_single_component_into_with_tables(
                    &mut state,
                    comp,
                    &tables,
                    0..full,
                    whole,
                )?;
                if !tail.is_empty() {
                    let mut scratch: Vec<u8> = try_filled_vec(strip_bytes, 128u8, "raw strip")?;
                    self.raw_stream_single_component_into_with_tables(
                        &mut state,
                        comp,
                        &tables,
                        full..full + 1,
                        &mut scratch,
                    )?;
                    tail.copy_from_slice(&scratch[..tail.len()]);
                }
            } else {
                // A memory limit was compared with the samples of the picture
                // (`check_header_limits`), without the padding of its blocks.
                let most: usize = match self.limits.max_memory {
                    Some(_) => data_size / bpp / strip_bytes,
                    None => layout.strip_count,
                };
                let mut at_once: usize = LEAST_GRAY_PLANE
                    .div_ceil(strip_bytes)
                    .min(layout.strip_count)
                    .min(most)
                    .max(1);
                let mut plane: Vec<u8> = try_filled_vec(at_once * strip_bytes, 128u8, "raw strip")
                    .or_else(|_| {
                        at_once = 1;
                        try_filled_vec(strip_bytes, 128u8, "raw strip")
                    })?;
                for strip in (0..layout.strip_count).step_by(at_once) {
                    let end: usize = (strip + at_once).min(layout.strip_count);
                    self.raw_stream_single_component_into_with_tables(
                        &mut state,
                        comp,
                        &tables,
                        strip..end,
                        &mut plane[..(end - strip) * strip_bytes],
                    )?;
                    let y_start: usize = strip * rows_per_strip;
                    let active_rows: usize = if y_start < out_height {
                        ((end - strip) * rows_per_strip).min(out_height - y_start)
                    } else {
                        0
                    };
                    if out_format == PixelFormat::Grayscale {
                        for r in 0..active_rows {
                            let dst_start: usize = (y_start + r) * out_width;
                            let src_start: usize = r * stride + x_off;
                            data[dst_start..dst_start + out_width]
                                .copy_from_slice(&plane[src_start..src_start + out_width]);
                        }
                    } else {
                        // Rows without padding between them are one long row,
                        // unless the row's number is needed for dithering.
                        let is_one_row: bool = x_off == 0
                            && stride == out_width
                            && !(out_format == PixelFormat::Rgb565 && self.dither_565);
                        let rows_at_once: usize = if is_one_row { active_rows.max(1) } else { 1 };
                        for r in (0..active_rows).step_by(rows_at_once) {
                            let out_y: usize = y_start + r;
                            let row: &[u8] =
                                &plane[r * stride + x_off..][..rows_at_once * out_width];
                            let out_row: &mut [u8] =
                                &mut data[out_y * row_bytes..][..rows_at_once * row_bytes];
                            self.expand_gray_row(out_format, pad_off, row, out_row, out_y);
                        }
                    }
                }
            }

            let warnings: Vec<DecodeWarning> = state.finish();
            return Ok(Some(self.build_strip_image(
                out_width,
                out_height,
                out_format,
                data,
                icc_profile,
                exif_data,
                xmp_data,
                iptc_data,
                warnings,
            )?));
        }

        // 3-component YCbCr path.
        let out_format: PixelFormat = self.output_format.unwrap_or(PixelFormat::Rgb);
        let y_comp: &RawComponentGeometry = &comps[0];
        let cb_comp: &RawComponentGeometry = &comps[1];
        let cr_comp: &RawComponentGeometry = &comps[2];

        // Standard YCbCr strip decoding requires luma to be maximally sampled
        // and evenly divisible by both chroma factors (inverted sampling falls
        // back to `output.rs` for P4-21 handling).
        if y_comp.horizontal_sampling != max_h
            || y_comp.vertical_sampling != max_v
            || !y_comp
                .horizontal_sampling
                .is_multiple_of(cb_comp.horizontal_sampling)
            || !y_comp
                .vertical_sampling
                .is_multiple_of(cb_comp.vertical_sampling)
            || !y_comp
                .horizontal_sampling
                .is_multiple_of(cr_comp.horizontal_sampling)
            || !y_comp
                .vertical_sampling
                .is_multiple_of(cr_comp.vertical_sampling)
        {
            return Ok(None);
        }

        let cb_hf: usize = y_comp.horizontal_sampling / cb_comp.horizontal_sampling;
        let cb_vf: usize = y_comp.vertical_sampling / cb_comp.vertical_sampling;
        let cr_hf: usize = y_comp.horizontal_sampling / cr_comp.horizontal_sampling;
        let cr_vf: usize = y_comp.vertical_sampling / cr_comp.vertical_sampling;
        let uniform_chroma: bool = cb_hf == cr_hf && cb_vf == cr_vf;

        let actual_cb_w: usize = out_width.div_ceil(cb_hf);
        let actual_cb_h: usize = out_height.div_ceil(cb_vf);
        let actual_cr_w: usize = out_width.div_ceil(cr_hf);
        let actual_cr_h: usize = out_height.div_ceil(cr_vf);

        let mode: StripColorMode = if cb_hf == 1 && cb_vf == 1 && cr_hf == 1 && cr_vf == 1 {
            StripColorMode::Pass444
        } else if uniform_chroma && self.uses_merged_rows(out_format, cb_hf, cb_vf) {
            StripColorMode::Merged
        } else if self.allows_fancy_horizontal(actual_cb_w)
            && uniform_chroma
            && cb_hf == 2
            && cb_vf == 2
        {
            StripColorMode::FancyH2V2
        } else if self.allows_fancy_horizontal(actual_cb_w)
            && uniform_chroma
            && cb_hf == 2
            && cb_vf == 1
        {
            StripColorMode::FancyH2V1
        } else if !self.fast_upsample && uniform_chroma && cb_hf == 1 && cb_vf == 2 {
            StripColorMode::FancyH1V2
        } else if self.is_nearest_chroma_eligible(cb_hf, cb_vf, actual_cb_w)
            && self.is_nearest_chroma_eligible(cr_hf, cr_vf, actual_cr_w)
        {
            StripColorMode::Nearest {
                cb_hf,
                cb_vf,
                cr_hf,
                cr_vf,
            }
        } else {
            // Mixed fancy + nearest chroma (e.g. Cb=2x2, Cr=1x1): rare, leave
            // on the general full-plane upsampler in `output.rs`.
            return Ok(None);
        };

        let bpp: usize = out_format.bytes_per_pixel();
        let out_layout: ImageLayout =
            ImageLayout::packed(out_width, out_height, bpp, "decode output buffer")?;
        let row_bytes: usize = out_layout.row_bytes();
        let data_size: usize = out_layout.packed_bytes();

        let mut scratch: [Vec<u8>; 3] = [
            try_filled_vec(
                y_comp.padded_width * y_comp.rows_per_strip,
                128u8,
                "raw strip",
            )?,
            try_filled_vec(
                cb_comp.padded_width * cb_comp.rows_per_strip,
                128u8,
                "raw strip",
            )?,
            try_filled_vec(
                cr_comp.padded_width * cr_comp.rows_per_strip,
                128u8,
                "raw strip",
            )?,
        ];
        let mut data: OutBuf<'_> = take_out_buf(sink, data_size)?;
        let out_bytes: &mut [u8] = &mut data;

        let y_w: usize = y_comp.padded_width;
        let cb_w: usize = cb_comp.padded_width;
        let cr_w: usize = cr_comp.padded_width;
        let y_rows_per_strip: usize = y_comp.rows_per_strip;
        let cb_rows_per_strip: usize = cb_comp.rows_per_strip;
        let y_off: usize = comp_x_offsets[0];
        let cb_off: usize = comp_x_offsets[1];
        let cr_off: usize = comp_x_offsets[2];
        let strip_count: usize = layout.strip_count;

        match mode {
            StripColorMode::Pass444 => {
                for strip in 0..strip_count {
                    self.raw_stream_strip_with_tables(
                        &mut state,
                        comps,
                        &tables,
                        strip,
                        &mut scratch,
                    )?;
                    let y_start: usize = strip * y_rows_per_strip;
                    let active_rows: usize = if y_start < out_height {
                        y_rows_per_strip.min(out_height - y_start)
                    } else {
                        0
                    };
                    let y_strip: &[u8] = &scratch[0];
                    let cb_strip: &[u8] = &scratch[1];
                    let cr_strip: &[u8] = &scratch[2];
                    for r in 0..active_rows {
                        let out_y: usize = y_start + r;
                        self.color_convert_row(
                            out_format,
                            &y_strip[r * y_w + y_off..],
                            &cb_strip[r * cb_w + cb_off..],
                            &cr_strip[r * cr_w + cr_off..],
                            &mut data[out_y * row_bytes..],
                            out_width,
                            out_y,
                        );
                    }
                }
            }
            StripColorMode::Merged => {
                debug_assert_eq!(cb_w, cr_w, "uniform_chroma implies equal plane strides");
                // A strip holds whole pairs of luma rows, so no pair of an
                // H2V2 image spans two strips.
                let mut rgb: Vec<u8> =
                    Self::merged_scratch(out_format, out_width, cb_vf.min(out_height))?;
                for strip in 0..strip_count {
                    self.raw_stream_strip_with_tables(
                        &mut state,
                        comps,
                        &tables,
                        strip,
                        &mut scratch,
                    )?;
                    let y_start: usize = strip * y_rows_per_strip;
                    if y_start >= out_height {
                        break;
                    }
                    let rows: MergedRows<'_> = MergedRows {
                        luma: &scratch[0][y_off..],
                        luma_stride: y_w,
                        cb: &scratch[1][cb_off..],
                        cr: &scratch[2][cr_off..],
                        chroma_stride: cb_w,
                        v_factor: cb_vf,
                    };
                    self.merge_rows(
                        &rows,
                        y_rows_per_strip.min(out_height - y_start),
                        out_width,
                        out_format,
                        &mut rgb,
                        &mut data[y_start * row_bytes..],
                    );
                }
            }
            StripColorMode::FancyH2V2 => {
                debug_assert_eq!(cb_w, cr_w, "uniform_chroma implies equal plane strides");
                let params: VerticalFancyParams = VerticalFancyParams {
                    out_width,
                    out_height,
                    row_bytes,
                    actual_cb_w,
                    actual_cb_h,
                    strip_count,
                    y_w,
                    cb_w,
                    cb_rows_per_strip,
                    y_off,
                    cb_off,
                    cr_off,
                };
                let upsampled_len: usize =
                    HalfChromaRows::upsampled_len(self, out_format, full_width)?;
                let mut row_arena: Vec<u8> = params.row_arena(upsampled_len)?;
                let (upsampled, border): (&mut [u8], &mut [u8]) =
                    row_arena.split_at_mut(upsampled_len);
                let mut rows: HalfChromaRows<'_> =
                    HalfChromaRows::new(self, out_format, actual_cb_w, upsampled)?;
                self.decode_vertical_fancy_strips(
                    &mut state,
                    comps,
                    &tables,
                    &mut scratch,
                    out_bytes,
                    &params,
                    border,
                    |y, cur, neighbor, out, out_y| {
                        rows.convert(self, y, cur, Some(neighbor), out, out_y);
                    },
                )?;
            }
            StripColorMode::FancyH2V1 => {
                debug_assert_eq!(cb_w, cr_w, "uniform_chroma implies equal plane strides");
                let upsampled_len: usize =
                    HalfChromaRows::upsampled_len(self, out_format, full_width)?;
                let mut upsampled: Vec<u8> =
                    try_zeroed_bytes(upsampled_len, "upsample row scratch")?;
                let mut rows: HalfChromaRows<'_> =
                    HalfChromaRows::new(self, out_format, actual_cb_w, &mut upsampled)?;
                for strip in 0..strip_count {
                    self.raw_stream_strip_with_tables(
                        &mut state,
                        comps,
                        &tables,
                        strip,
                        &mut scratch,
                    )?;
                    let y_start: usize = strip * y_rows_per_strip;
                    let active_rows: usize = if y_start < out_height {
                        y_rows_per_strip.min(out_height - y_start)
                    } else {
                        0
                    };
                    let y_strip: &[u8] = &scratch[0];
                    let cb_strip: &[u8] = &scratch[1];
                    let cr_strip: &[u8] = &scratch[2];
                    for r in 0..active_rows {
                        let out_y: usize = y_start + r;
                        rows.convert(
                            self,
                            &y_strip[r * y_w + y_off..][..out_width],
                            [
                                &cb_strip[r * cb_w + cb_off..][..actual_cb_w],
                                &cr_strip[r * cb_w + cr_off..][..actual_cb_w],
                            ],
                            None,
                            &mut data[out_y * row_bytes..][..row_bytes],
                            out_y,
                        );
                    }
                }
            }
            StripColorMode::FancyH1V2 => {
                debug_assert_eq!(cb_w, cr_w, "uniform_chroma implies equal plane strides");
                let params: VerticalFancyParams = VerticalFancyParams {
                    out_width,
                    out_height,
                    row_bytes,
                    actual_cb_w,
                    actual_cb_h,
                    strip_count,
                    y_w,
                    cb_w,
                    cb_rows_per_strip,
                    y_off,
                    cb_off,
                    cr_off,
                };
                let upsampled_len: usize = checked_span(&[full_width, 2], "upsample row scratch")?;
                let mut row_arena: Vec<u8> = params.row_arena(upsampled_len)?;
                let (upsampled, border): (&mut [u8], &mut [u8]) =
                    row_arena.split_at_mut(upsampled_len);
                let (cb_row, cr_row): (&mut [u8], &mut [u8]) = upsampled.split_at_mut(full_width);
                self.decode_vertical_fancy_strips(
                    &mut state,
                    comps,
                    &tables,
                    &mut scratch,
                    out_bytes,
                    &params,
                    border,
                    |y, cur, neighbor, out, out_y| {
                        let bias: u16 = if out_y % 2 == 0 { 1 } else { 2 };
                        Self::fancy_h1v2_row(cur[0], neighbor[0], cb_row, actual_cb_w, bias);
                        Self::fancy_h1v2_row(cur[1], neighbor[1], cr_row, actual_cb_w, bias);
                        self.color_convert_row(
                            out_format, y, cb_row, cr_row, out, out_width, out_y,
                        );
                    },
                )?;
            }
            StripColorMode::Nearest {
                cb_hf,
                cb_vf,
                cr_hf,
                cr_vf,
            } => {
                let arena_bytes: usize = checked_span(&[full_width, 2], "upsample row scratch")?;
                let mut row_arena: Vec<u8> = try_zeroed_bytes(arena_bytes, "upsample row scratch")?;
                let (cb_row, cr_row): (&mut [u8], &mut [u8]) = row_arena.split_at_mut(full_width);

                for strip in 0..strip_count {
                    self.raw_stream_strip_with_tables(
                        &mut state,
                        comps,
                        &tables,
                        strip,
                        &mut scratch,
                    )?;
                    let y_start: usize = strip * y_rows_per_strip;
                    let active_rows: usize = if y_start < out_height {
                        y_rows_per_strip.min(out_height - y_start)
                    } else {
                        0
                    };
                    let y_strip: &[u8] = &scratch[0];
                    let cb_strip: &[u8] = &scratch[1];
                    let cr_strip: &[u8] = &scratch[2];

                    // Rows of a component that is not expanded horizontally
                    // are read where they are.
                    let mut last_cb_local: usize = usize::MAX;
                    let mut last_cr_local: usize = usize::MAX;
                    for r in 0..active_rows {
                        let out_y: usize = y_start + r;
                        let cb_local: usize = r / cb_vf;
                        let cr_local: usize = r / cr_vf;
                        debug_assert!(strip * cb_rows_per_strip + cb_local < actual_cb_h);
                        debug_assert!(strip * cr_comp.rows_per_strip + cr_local < actual_cr_h);
                        let cb_src: &[u8] = &cb_strip[cb_local * cb_w + cb_off..][..actual_cb_w];
                        let cr_src: &[u8] = &cr_strip[cr_local * cr_w + cr_off..][..actual_cr_w];
                        if cb_hf > 1 && cb_local != last_cb_local {
                            expand_nearest_row(cb_src, cb_row, cb_hf);
                            last_cb_local = cb_local;
                        }
                        if cr_hf > 1 && cr_local != last_cr_local {
                            expand_nearest_row(cr_src, cr_row, cr_hf);
                            last_cr_local = cr_local;
                        }
                        self.color_convert_row(
                            out_format,
                            &y_strip[r * y_w + y_off..],
                            if cb_hf > 1 { &*cb_row } else { cb_src },
                            if cr_hf > 1 { &*cr_row } else { cr_src },
                            &mut data[out_y * row_bytes..],
                            out_width,
                            out_y,
                        );
                    }
                }
            }
        }

        let warnings: Vec<DecodeWarning> = state.finish();
        Ok(Some(self.build_strip_image(
            out_width,
            out_height,
            out_format,
            data,
            icc_profile,
            exif_data,
            xmp_data,
            iptc_data,
            warnings,
        )?))
    }
}

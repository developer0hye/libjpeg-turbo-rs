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

use super::color::fancy_h2v2_row_dispatch;
use super::output::{expand_gray_row, pad_alpha_offset, take_out_buf, OutBuf};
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

/// Which per-strip upsample + color-convert strategy a 3-component YCbCr
/// baseline stream uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StripColorMode {
    Pass444,
    MergedH2V1,
    MergedH2V2,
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

/// Pack one RGB8 row into little-endian RGB565 (5-6-5 truncation, matching
/// `output.rs`'s merged RGB565 writer and C libjpeg-turbo's `PACK_SHORT_565`
/// byte layout in `jdcolor.c:461-465` / `jdmerge.c`).
fn pack_rgb_row_to_rgb565(rgb: &[u8], dst: &mut [u8], width: usize) {
    for (px, out_px) in rgb.chunks_exact(3).take(width).zip(dst.chunks_exact_mut(2)) {
        let r: u16 = u16::from(px[0]);
        let g: u16 = u16::from(px[1]);
        let b: u16 = u16::from(px[2]);
        let word: u16 = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3);
        out_px.copy_from_slice(&word.to_le_bytes());
    }
}

/// Horizontal replication of one chroma row (`dst[x] = src[x / hf]`), matching
/// `output.rs`'s nearest/box row-streaming expansion.
fn expand_nearest_row(src: &[u8], hf: usize, out: &mut [u8]) {
    if hf == 1 {
        out[..src.len()].copy_from_slice(src);
    } else {
        for (sx, &v) in src.iter().enumerate() {
            let start: usize = sx * hf;
            out[start..start + hf].fill(v);
        }
    }
}

/// Immutable per-decode parameters shared by the vertical fancy strip driver
/// (`FancyH2V2` and `FancyH1V2`).
struct VerticalFancyParams {
    out_format: PixelFormat,
    out_width: usize,
    out_height: usize,
    row_bytes: usize,
    full_width: usize,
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
    /// `filter_row(cur, neighbor, out, actual_cb_w, is_bottom_row)` computes
    /// one upsampled chroma row from the current chroma row and its vertical
    /// neighbor (`is_bottom_row == false` for the top pixel row of a chroma
    /// pair, `true` for the bottom pixel row).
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
        filter_row: F,
    ) -> Result<()>
    where
        F: Fn(&[u8], &[u8], &mut [u8], usize, bool),
    {
        let border_y_len: usize = if p.strip_count > 1 { p.out_width } else { 0 };
        let border_c_len: usize = if p.strip_count > 1 { p.actual_cb_w } else { 0 };
        let upsample_bytes: usize = checked_span(&[p.full_width, 2], "upsample row scratch")?;
        let border_c_bytes: usize = checked_span(&[border_c_len, 2], "strip border chroma rows")?;
        let arena_bytes: usize = upsample_bytes
            .checked_add(border_y_len)
            .and_then(|n| n.checked_add(border_c_bytes))
            .ok_or(crate::common::error::JpegError::LimitExceeded {
                what: "upsample row scratch",
                actual: u64::MAX,
                limit: isize::MAX as u64,
            })?;
        let mut row_arena: Vec<u8> = try_zeroed_bytes(arena_bytes, "upsample row scratch")?;
        let (cb_row, rest): (&mut [u8], &mut [u8]) = row_arena.split_at_mut(p.full_width);
        let (cr_row, rest): (&mut [u8], &mut [u8]) = rest.split_at_mut(p.full_width);
        let (saved_last_y, rest): (&mut [u8], &mut [u8]) = rest.split_at_mut(border_y_len);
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
                filter_row(saved_last_cb, cb_below, cb_row, p.actual_cb_w, true);
                filter_row(saved_last_cr, cr_below, cr_row, p.actual_cb_w, true);
                self.color_convert_row(
                    p.out_format,
                    saved_last_y,
                    cb_row,
                    cr_row,
                    &mut out_bytes[out_y_bot * p.row_bytes..],
                    p.out_width,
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
                    filter_row(cb_cur, cb_above, cb_row, p.actual_cb_w, false);
                    filter_row(cr_cur, cr_above, cr_row, p.actual_cb_w, false);
                    self.color_convert_row(
                        p.out_format,
                        &y_strip[(cy_in_strip * 2) * p.y_w + p.y_off..],
                        cb_row,
                        cr_row,
                        &mut out_bytes[out_y_top * p.row_bytes..],
                        p.out_width,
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
                    filter_row(cb_cur, cb_below, cb_row, p.actual_cb_w, true);
                    filter_row(cr_cur, cr_below, cr_row, p.actual_cb_w, true);
                    self.color_convert_row(
                        p.out_format,
                        &y_strip[(cy_in_strip * 2 + 1) * p.y_w + p.y_off..],
                        cb_row,
                        cr_row,
                        &mut out_bytes[out_y_bot * p.row_bytes..],
                        p.out_width,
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
                *off = (cx * comp_w / full_width).min(last_col);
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
                // Direct-into-output fast path: every full strip decodes
                // straight into `data` with zero strip allocation and zero
                // copy; only a partial bottom strip needs a scratch buffer.
                let mut tail_scratch: Vec<u8> = Vec::new();
                for strip in 0..layout.strip_count {
                    let y_start: usize = strip * rows_per_strip;
                    if y_start + rows_per_strip <= out_height {
                        let dst_start: usize = y_start * out_width;
                        self.raw_stream_single_component_into_with_tables(
                            &mut state,
                            comp,
                            &tables,
                            strip,
                            &mut data[dst_start..dst_start + strip_bytes],
                        )?;
                    } else {
                        if tail_scratch.is_empty() {
                            tail_scratch = try_filled_vec(strip_bytes, 128u8, "raw strip")?;
                        }
                        self.raw_stream_single_component_into_with_tables(
                            &mut state,
                            comp,
                            &tables,
                            strip,
                            &mut tail_scratch,
                        )?;
                        let active_rows: usize = out_height - y_start;
                        let dst_start: usize = y_start * out_width;
                        let copy_len: usize = active_rows * out_width;
                        data[dst_start..dst_start + copy_len]
                            .copy_from_slice(&tail_scratch[..copy_len]);
                    }
                }
            } else {
                let mut plane: Vec<u8> = try_filled_vec(strip_bytes, 128u8, "raw strip")?;
                for strip in 0..layout.strip_count {
                    self.raw_stream_single_component_into_with_tables(
                        &mut state, comp, &tables, strip, &mut plane,
                    )?;
                    let y_start: usize = strip * rows_per_strip;
                    let active_rows: usize = if y_start < out_height {
                        rows_per_strip.min(out_height - y_start)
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
                        for r in 0..active_rows {
                            let out_y: usize = y_start + r;
                            let row: &[u8] =
                                &plane[r * stride + x_off..r * stride + x_off + out_width];
                            let out_row: &mut [u8] =
                                &mut data[out_y * row_bytes..(out_y + 1) * row_bytes];
                            expand_gray_row(
                                out_format,
                                self.dither_565,
                                pad_off,
                                row,
                                out_row,
                                out_width,
                                out_y,
                            );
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

        let merged_rgb565_ok: bool = out_format == PixelFormat::Rgb565 && !self.dither_565;

        let mode: StripColorMode = if cb_hf == 1 && cb_vf == 1 && cr_hf == 1 && cr_vf == 1 {
            StripColorMode::Pass444
        } else if self.merged_upsample
            && uniform_chroma
            && (out_format == PixelFormat::Rgb || merged_rgb565_ok)
            && cb_hf == 2
            && cb_vf == 1
        {
            StripColorMode::MergedH2V1
        } else if self.merged_upsample
            && uniform_chroma
            && (out_format == PixelFormat::Rgb || merged_rgb565_ok)
            && cb_hf == 2
            && cb_vf == 2
        {
            StripColorMode::MergedH2V2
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
            StripColorMode::MergedH2V1 => {
                let mut rgb_row: Vec<u8> = if out_format == PixelFormat::Rgb565 {
                    let len: usize = checked_span(&[out_width, 3], "merged RGB565 row scratch")?;
                    try_zeroed_bytes(len, "merged RGB565 row scratch")?
                } else {
                    Vec::new()
                };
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
                        if out_format == PixelFormat::Rgb {
                            Self::merged_h2v1(
                                &y_strip[r * y_w + y_off..],
                                &cb_strip[r * cb_w + cb_off..],
                                &cr_strip[r * cr_w + cr_off..],
                                &mut data[out_y * row_bytes..],
                                out_width,
                            );
                        } else {
                            Self::merged_h2v1(
                                &y_strip[r * y_w + y_off..],
                                &cb_strip[r * cb_w + cb_off..],
                                &cr_strip[r * cr_w + cr_off..],
                                &mut rgb_row,
                                out_width,
                            );
                            pack_rgb_row_to_rgb565(
                                &rgb_row,
                                &mut data[out_y * row_bytes..(out_y + 1) * row_bytes],
                                out_width,
                            );
                        }
                    }
                }
            }
            StripColorMode::MergedH2V2 => {
                let rgb_row_len: usize = if out_format == PixelFormat::Rgb565 {
                    checked_span(&[out_width, 3], "merged RGB565 row scratch")?
                } else {
                    0
                };
                let mut rgb_rows: Vec<u8> = if rgb_row_len > 0 {
                    let len: usize = checked_span(&[rgb_row_len, 2], "merged RGB565 row scratch")?;
                    try_zeroed_bytes(len, "merged RGB565 row scratch")?
                } else {
                    Vec::new()
                };
                let (rgb_row0, rgb_row1): (&mut [u8], &mut [u8]) =
                    rgb_rows.split_at_mut(rgb_row_len);
                for strip in 0..strip_count {
                    self.raw_stream_strip_with_tables(
                        &mut state,
                        comps,
                        &tables,
                        strip,
                        &mut scratch,
                    )?;
                    let y_start: usize = strip * y_rows_per_strip;
                    let y_strip: &[u8] = &scratch[0];
                    let cb_strip: &[u8] = &scratch[1];
                    let cr_strip: &[u8] = &scratch[2];
                    for cy_in_strip in 0..cb_rows_per_strip {
                        let y0: usize = y_start + cy_in_strip * 2;
                        if y0 >= out_height {
                            break;
                        }
                        let y1: usize = y0 + 1;
                        let cb_src: &[u8] = &cb_strip[cy_in_strip * cb_w + cb_off..];
                        let cr_src: &[u8] = &cr_strip[cy_in_strip * cr_w + cr_off..];
                        let y_src0: &[u8] = &y_strip[(cy_in_strip * 2) * y_w + y_off..];
                        if y1 < out_height {
                            let y_src1: &[u8] = &y_strip[(cy_in_strip * 2 + 1) * y_w + y_off..];
                            if out_format == PixelFormat::Rgb {
                                let out0_start: usize = y0 * row_bytes;
                                let out1_start: usize = y1 * row_bytes;
                                let (top, bottom) = data.split_at_mut(out1_start);
                                Self::merged_h2v2(
                                    y_src0,
                                    y_src1,
                                    cb_src,
                                    cr_src,
                                    &mut top[out0_start..],
                                    bottom,
                                    out_width,
                                );
                            } else {
                                Self::merged_h2v2(
                                    y_src0, y_src1, cb_src, cr_src, rgb_row0, rgb_row1, out_width,
                                );
                                pack_rgb_row_to_rgb565(
                                    rgb_row0,
                                    &mut data[y0 * row_bytes..(y0 + 1) * row_bytes],
                                    out_width,
                                );
                                pack_rgb_row_to_rgb565(
                                    rgb_row1,
                                    &mut data[y1 * row_bytes..(y1 + 1) * row_bytes],
                                    out_width,
                                );
                            }
                        } else if out_format == PixelFormat::Rgb {
                            Self::merged_h2v1(
                                y_src0,
                                cb_src,
                                cr_src,
                                &mut data[y0 * row_bytes..],
                                out_width,
                            );
                        } else {
                            Self::merged_h2v1(y_src0, cb_src, cr_src, rgb_row0, out_width);
                            pack_rgb_row_to_rgb565(
                                rgb_row0,
                                &mut data[y0 * row_bytes..(y0 + 1) * row_bytes],
                                out_width,
                            );
                        }
                    }
                }
            }
            StripColorMode::FancyH2V2 => {
                debug_assert_eq!(cb_w, cr_w, "uniform_chroma implies equal plane strides");
                let params: VerticalFancyParams = VerticalFancyParams {
                    out_format,
                    out_width,
                    out_height,
                    row_bytes,
                    full_width,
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
                self.decode_vertical_fancy_strips(
                    &mut state,
                    comps,
                    &tables,
                    &mut scratch,
                    out_bytes,
                    &params,
                    |cur, neighbor, out, width, _is_bottom| {
                        fancy_h2v2_row_dispatch(cur, neighbor, out, width);
                    },
                )?;
            }
            StripColorMode::FancyH2V1 => {
                debug_assert_eq!(cb_w, cr_w, "uniform_chroma implies equal plane strides");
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
                    for r in 0..active_rows {
                        let out_y: usize = y_start + r;
                        let cb_src: &[u8] = &cb_strip[r * cb_w + cb_off..][..actual_cb_w];
                        let cr_src: &[u8] = &cr_strip[r * cb_w + cr_off..][..actual_cb_w];
                        self.fancy_upsample_h2v1(cb_src, actual_cb_w, cb_row);
                        self.fancy_upsample_h2v1(cr_src, actual_cb_w, cr_row);
                        self.color_convert_row(
                            out_format,
                            &y_strip[r * y_w + y_off..],
                            cb_row,
                            cr_row,
                            &mut data[out_y * row_bytes..],
                            out_width,
                            out_y,
                        );
                    }
                }
            }
            StripColorMode::FancyH1V2 => {
                debug_assert_eq!(cb_w, cr_w, "uniform_chroma implies equal plane strides");
                let params: VerticalFancyParams = VerticalFancyParams {
                    out_format,
                    out_width,
                    out_height,
                    row_bytes,
                    full_width,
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
                self.decode_vertical_fancy_strips(
                    &mut state,
                    comps,
                    &tables,
                    &mut scratch,
                    out_bytes,
                    &params,
                    |cur, neighbor, out, width, is_bottom| {
                        let bias: u16 = if is_bottom { 2 } else { 1 };
                        Self::fancy_h1v2_row(cur, neighbor, out, width, bias);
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

                    let mut last_cb_local: usize = usize::MAX;
                    let mut last_cr_local: usize = usize::MAX;
                    for r in 0..active_rows {
                        let out_y: usize = y_start + r;
                        let cb_local: usize = r / cb_vf;
                        let cr_local: usize = r / cr_vf;
                        debug_assert!(strip * cb_rows_per_strip + cb_local < actual_cb_h);
                        debug_assert!(strip * cr_comp.rows_per_strip + cr_local < actual_cr_h);
                        if cb_local != last_cb_local {
                            let cb_src: &[u8] =
                                &cb_strip[cb_local * cb_w + cb_off..][..actual_cb_w];
                            expand_nearest_row(cb_src, cb_hf, cb_row);
                            last_cb_local = cb_local;
                        }
                        if cr_local != last_cr_local {
                            let cr_src: &[u8] =
                                &cr_strip[cr_local * cr_w + cr_off..][..actual_cr_w];
                            expand_nearest_row(cr_src, cr_hf, cr_row);
                            last_cr_local = cr_local;
                        }
                        self.color_convert_row(
                            out_format,
                            &y_strip[r * y_w + y_off..],
                            cb_row,
                            cr_row,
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

//! Backend of [`crate::RawStripReader`]: raw component planes decoded one
//! iMCU row at a time.
//!
//! A single-scan Huffman stream is entropy-decoded and IDCTed one MCU row per
//! call into a scratch strip, so the working set is one iMCU row of every
//! component (libjpeg's single-pass `jdcoefct.c` controller has the same
//! shape). Every other stream falls back to [`Decoder::decode_raw`], and the
//! reader serves strips out of its planes: progressive and multi-scan streams
//! need the whole frame's coefficients before any row is final, and
//! arithmetic-coded ones are not streamed yet (P4-268 item 3).
//!
//! The row loops mirror `decode_baseline_planes` and
//! `decode_non_interleaved_baseline_planes` sample for sample, padding
//! included, so a strip's padded rows equal the matching rows of
//! `decode_raw`'s planes (`tests/raw_strips.rs` pins both that and libjpeg's
//! `jpeg_read_raw_data`).

use super::baseline::WarningLog;
use super::color::IdctLayout;
use super::run_rows::{RowRun, RunComponent, ScanCursor, ScanRuns};
use super::Decoder;
use crate::api::raw_strips::{RawComponentGeometry, RawGeometry};
use crate::common::error::{DecodeWarning, JpegError, Result};
use crate::common::huffman_table::HuffmanTable;
use crate::common::quant_table::QuantTable;
use crate::common::try_alloc::try_filled_vec;
use crate::common::types::{ComponentInfo, FrameHeader, ScanComponentSelector};
use crate::decode::bitstream::{short_segment_error, BitReader};
use crate::decode::entropy::{self, McuComponentPlan, McuDecoder};
use crate::decode::huffman::{check_dc_tables, DcOnlyTable};
use crate::decode::marker::ScanInfo;
use alloc::{format, string::String, vec::Vec};
use core::ops::Range;

/// The two single-scan layouts the strip loop decodes directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamLayout {
    /// One scan holding every component, walked in MCUs.
    Interleaved,
    /// One scan of the frame's only component, walked in blocks (T.81
    /// A.2.2: a single-component scan is non-interleaved whatever its
    /// sampling factors).
    SingleComponent {
        encoded_blocks_x: usize,
        encoded_blocks_y: usize,
    },
}

/// One scan component's DC predictor slot and Huffman table selectors,
/// validated when the reader is created so a strip only indexes them.
#[derive(Debug, Clone, Copy, Default)]
struct ComponentPlan {
    /// Frame index of the component, which keys its DC predictor.
    dc_predictor: usize,
    dc_table: u8,
    ac_table: u8,
}

/// Entropy-decoder state carried from one strip to the next.
pub(crate) struct RawStreamState<'a> {
    layout: StreamLayout,
    /// One entry per scan component, in scan order (frames hold at most
    /// four, P4-56).
    plan: [ComponentPlan; 4],
    /// Lookups for blocks without AC terms, as in `decode_baseline_planes`
    /// (#793). Only large, sparse scans of a strict decode have them, and only
    /// where there are no `runs`.
    short_blocks: [Option<DcOnlyTable>; 4],
    /// For the MCUs that are nothing out of the ordinary (one item or none).
    runs: Vec<ScanRuns>,
    /// Destination geometry of each component's blocks inside its strip.
    idct: [IdctLayout; 4],
    bit_reader: BitReader<'a>,
    mcu_decoder: McuDecoder,
    /// MCUs (interleaved) or blocks (single component) decoded so far, for
    /// restart-interval bookkeeping.
    mcu_count: u32,
    expected_rst: u8,
    /// Single-component lenient decodes warn once per scan, not per block.
    scan_error: bool,
    warnings: WarningLog,
    mcus_x: usize,
    total_units: usize,
}

impl<'a> RawStreamState<'a> {
    /// The warnings the streamed decode recovered from, capped and counted
    /// as `decode_raw` caps them.
    pub(crate) fn finish(self) -> Vec<DecodeWarning> {
        self.warnings.finish()
    }
}

/// Stack-resident geometry of an 8-bit 1/1 strip decode (at most four
/// components, P4-56), avoiding a `Vec<RawComponentGeometry>` allocation for
/// the geometry itself while sharing the exact geometry rules with
/// [`RawGeometry`].
pub(super) struct StripLayout {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) strip_count: usize,
    pub(super) strip_height: usize,
    num_components: usize,
    components: [RawComponentGeometry; 4],
}

impl StripLayout {
    pub(super) fn components(&self) -> &[RawComponentGeometry] {
        &self.components[..self.num_components]
    }
}

/// Quantization tables, Huffman tables, and restart interval resolved once per
/// scan so the per-strip pixel decode loop (`strip_output.rs`) does not repeat
/// table lookups on every iMCU row.
pub(super) struct ResolvedStripTables<'b> {
    quant_tables: [&'b QuantTable; 4],
    huffman: [(&'b HuffmanTable, &'b HuffmanTable); 4],
    restart_interval: u32,
}

const EMPTY_COMP_GEOMETRY: RawComponentGeometry = RawComponentGeometry {
    id: 0,
    horizontal_sampling: 0,
    vertical_sampling: 0,
    width: 0,
    height: 0,
    padded_width: 0,
    rows_per_strip: 0,
};

/// Verify that a component's strip geometry matches `mcus_x` and that its
/// destination slice holds `strips` times `padded_width * rows_per_strip`
/// bytes.
fn comp_strips_match(
    comp: &RawComponentGeometry,
    mcus_x: usize,
    strips: usize,
    dst_len: usize,
) -> bool {
    Some(comp.rows_per_strip) == comp.vertical_sampling.checked_mul(8)
        && comp
            .horizontal_sampling
            .checked_mul(8)
            .and_then(|row| row.checked_mul(mcus_x))
            == Some(comp.padded_width)
        && comp
            .padded_width
            .checked_mul(comp.rows_per_strip)
            .and_then(|strip| strip.checked_mul(strips))
            == Some(dst_len)
}

impl<'a> Decoder<'a> {
    /// The geometry of a raw strip decode, after refusing what the reader
    /// cannot honor: only 1/1 output (`decode_raw` always reconstructs at
    /// 8x8), no crop, 8-bit DCT frames. Runs the same marker and limit
    /// checks `decode_raw` does, before any entropy work.
    pub(crate) fn raw_strip_geometry(&self) -> Result<RawGeometry> {
        if self.crop_x.is_some() || self.crop_y.is_some() {
            return Err(JpegError::Unsupported(String::from(
                "raw strip decode does not support cropping",
            )));
        }
        let layout: StripLayout = self.raw_strip_layout_inner(true)?;
        let mut components: Vec<RawComponentGeometry> = Vec::new();
        components
            .try_reserve_exact(layout.components().len())
            .map_err(|_| JpegError::AllocationFailed {
                what: "raw strip geometry",
                bytes: core::mem::size_of_val(layout.components()) as u64,
            })?;
        components.extend_from_slice(layout.components());
        Ok(RawGeometry {
            width: layout.width,
            height: layout.height,
            strip_count: layout.strip_count,
            strip_height: layout.strip_height,
            components,
        })
    }

    /// Stack-resident geometry of an 8-bit 1/1 strip decode for `strip_output.rs`,
    /// where `decode_image_with_sink` / `decode_image_inner` have already run
    /// marker-warning and header-limit checks and validated any crop region.
    pub(super) fn raw_strip_layout_for_pixel_decode(&self) -> Result<StripLayout> {
        self.raw_strip_layout_inner(false)
    }

    fn raw_strip_layout_inner(&self, check_warnings_and_limits: bool) -> Result<StripLayout> {
        if self.scale.block_size() != 8 {
            return Err(JpegError::Unsupported(format!(
                "raw strip decode at scale {}/{} (only 1/1 supported)",
                self.scale.num(),
                self.scale.denom()
            )));
        }
        if check_warnings_and_limits {
            self.check_marker_warnings(self.stop_on_warning)?;
            self.check_header_limits()?;
        }
        let frame: &FrameHeader = &self.metadata.frame;
        if frame.is_lossless {
            return Err(JpegError::Unsupported(String::from(
                "raw strip decode of a lossless frame (no DCT blocks)",
            )));
        }
        if frame.precision != 8 {
            return Err(JpegError::Unsupported(format!(
                "sample precision {} (only 8-bit supported)",
                frame.precision
            )));
        }
        let width: usize = frame.width as usize;
        let height: usize = frame.height as usize;
        // A zero height is a DNL-defined frame, which libjpeg refuses
        // (`JERR_EMPTY_IMAGE`, jdmarker.c `get_sof`); without the check the
        // reader would return zero strips for it as if it were an image.
        if width == 0 || height == 0 {
            return Err(JpegError::CorruptData(String::from(
                "empty JPEG image (DNL not supported)",
            )));
        }
        if frame.components.len() > 4 {
            return Err(JpegError::Unsupported(format!(
                "unsupported component count {} (max 4)",
                frame.components.len()
            )));
        }
        // `decode_raw` resolves every component's table before decoding;
        // checking here keeps the reader's refusals identical even for the
        // whole-frame fallback, which runs only on the first strip.
        self.raw_strip_quant_tables()?;
        let max_h: usize = frame
            .components
            .iter()
            .map(|c| c.horizontal_sampling as usize)
            .max()
            .unwrap_or(1);
        let max_v: usize = frame
            .components
            .iter()
            .map(|c| c.vertical_sampling as usize)
            .max()
            .unwrap_or(1);
        let block_size: usize = 8;
        let mcus_x: usize = width.div_ceil(max_h * block_size);
        let mcus_y: usize = height.div_ceil(max_v * block_size);
        let mut components: [RawComponentGeometry; 4] = [EMPTY_COMP_GEOMETRY; 4];
        for (slot, c) in components.iter_mut().zip(frame.components.iter()) {
            let h: usize = c.horizontal_sampling as usize;
            let v: usize = c.vertical_sampling as usize;
            let padded_width: usize =
                crate::common::layout::checked_span(&[mcus_x, h, block_size], "raw strip row")?;
            // One strip of this component must be addressable as well.
            crate::common::layout::checked_span(&[padded_width, v, block_size], "raw strip")?;
            *slot = RawComponentGeometry {
                id: c.id,
                horizontal_sampling: h,
                vertical_sampling: v,
                // libjpeg's `downsampled_width` / `downsampled_height`
                // (`jdmaster.c`), the component's active area.
                width: (width * h).div_ceil(max_h),
                height: (height * v).div_ceil(max_v),
                padded_width,
                rows_per_strip: v * block_size,
            };
        }
        Ok(StripLayout {
            width,
            height,
            strip_count: mcus_y,
            strip_height: max_v * block_size,
            num_components: frame.components.len(),
            components,
        })
    }

    /// Entropy state for a streamed strip decode, or `None` when the stream
    /// needs the whole-frame fallback. `geometry` is
    /// [`Self::raw_strip_geometry`]'s, which has already refused lossless
    /// frames and precisions other than 8.
    pub(crate) fn raw_stream_begin(
        &self,
        geometry: &RawGeometry,
    ) -> Result<Option<RawStreamState<'a>>> {
        self.raw_stream_begin_components(&geometry.components, geometry.strip_count)
    }

    /// Component-slice variant of [`Self::raw_stream_begin`], shared with
    /// `strip_output.rs` so pixel decodes do not allocate a `Vec` for geometry.
    pub(super) fn raw_stream_begin_components(
        &self,
        components: &[RawComponentGeometry],
        strip_count: usize,
    ) -> Result<Option<RawStreamState<'a>>> {
        let frame: &FrameHeader = &self.metadata.frame;
        let is_single_scan: bool = self.metadata.scans.len() <= 1;
        if frame.is_progressive
            || self.metadata.is_arithmetic
            || !is_single_scan
            || self.prefilled_baseline_planes.borrow().is_some()
        {
            return Ok(None);
        }
        let first: &RawComponentGeometry = components
            .first()
            .ok_or_else(|| JpegError::CorruptData(String::from("frame has no components")))?;
        let mcus_x: usize = first.padded_width / (first.horizontal_sampling * 8);
        let raw_data: &'a [u8] = self.raw_data;
        let scan_components: usize = self.metadata.scan.components.len();
        let mut plan: [ComponentPlan; 4] = [ComponentPlan::default(); 4];
        let mut short_blocks: [Option<DcOnlyTable>; 4] = Default::default();
        // Seed the array with the first layout, so that no slot is invalid.
        let mut idct: [IdctLayout; 4] = [IdctLayout::new(8, first.padded_width)?; 4];
        for (slot, comp) in idct.iter_mut().zip(components).skip(1) {
            *slot = IdctLayout::new(8, comp.padded_width)?;
        }

        if frame.components.len() == 1 && scan_components == 1 {
            // `decode_baseline_planes` routes this to the block raster.
            let Some(scan_info) = self.metadata.scans.first() else {
                return Ok(None);
            };
            let scan_comp: &ScanComponentSelector =
                scan_info.header.components.first().ok_or_else(|| {
                    JpegError::CorruptData(String::from("scan selects no component"))
                })?;
            // Resolved now so a missing table fails before any strip.
            check_dc_tables(&scan_info.header, &scan_info.dc_huffman_tables, false)?;
            let dc_table: &HuffmanTable =
                Self::resolve_table(&scan_info.dc_huffman_tables, scan_comp.dc_table_index, "DC")?;
            let ac_table: &HuffmanTable =
                Self::resolve_table(&scan_info.ac_huffman_tables, scan_comp.ac_table_index, "AC")?;
            plan[0] = ComponentPlan {
                dc_predictor: 0,
                dc_table: scan_comp.dc_table_index,
                ac_table: scan_comp.ac_table_index,
            };
            // T.81 A.2.3: the coded blocks cover the component's active area.
            let encoded_blocks_x: usize = first.width.div_ceil(8);
            let encoded_blocks_y: usize = first.height.div_ceil(8);
            let entropy: &'a [u8] = raw_data.get(scan_info.data_offset..).ok_or_else(|| {
                JpegError::CorruptData(String::from("scan data offset past the end"))
            })?;
            let runs: Vec<ScanRuns> = self
                .scan_runs(
                    core::iter::once((dc_table, ac_table)),
                    1,
                    encoded_blocks_x,
                    entropy.len(),
                )
                .unwrap_or_default();
            if runs.is_empty() {
                short_blocks[0] = DcOnlyTable::for_scan(
                    dc_table,
                    ac_table,
                    encoded_blocks_x * encoded_blocks_y,
                    entropy.len(),
                );
            }
            return Ok(Some(RawStreamState {
                layout: StreamLayout::SingleComponent {
                    encoded_blocks_x,
                    encoded_blocks_y,
                },
                plan,
                short_blocks,
                runs,
                idct,
                bit_reader: BitReader::new(entropy),
                mcu_decoder: McuDecoder::new(1),
                mcu_count: 0,
                expected_rst: 0,
                scan_error: false,
                warnings: WarningLog::new(),
                mcus_x,
                total_units: encoded_blocks_x * encoded_blocks_y,
            }));
        }

        if frame.components.len() > 1 && scan_components == frame.components.len() {
            // Validates every selector once; the strips then only index.
            let mcu_plan: Vec<McuComponentPlan<'_>> = entropy::resolve_mcu_plan(
                frame,
                &self.metadata.scan,
                &self.metadata.dc_huffman_tables,
                &self.metadata.ac_huffman_tables,
            )?;
            if mcu_plan.len() < frame.components.len() {
                return Err(JpegError::CorruptData(format!(
                    "SOS references {} components but frame has {}",
                    mcu_plan.len(),
                    frame.components.len()
                )));
            }
            for (slot, (entry, scan_comp)) in plan
                .iter_mut()
                .zip(mcu_plan.iter().zip(self.metadata.scan.components.iter()))
            {
                *slot = ComponentPlan {
                    dc_predictor: entry.comp_idx,
                    dc_table: scan_comp.dc_table_index,
                    ac_table: scan_comp.ac_table_index,
                };
            }
            let entropy: &'a [u8] = raw_data
                .get(self.metadata.entropy_data_offset..)
                .ok_or_else(|| {
                    JpegError::CorruptData(String::from("scan data offset past the end"))
                })?;
            let blocks_per_mcu: usize = mcu_plan.iter().map(|entry| entry.num_blocks).sum();
            let tables = mcu_plan
                .iter()
                .map(|entry| (entry.dc_table, entry.ac_table));
            let runs: Vec<ScanRuns> = self
                .scan_runs(tables, blocks_per_mcu, mcus_x, entropy.len())
                .unwrap_or_default();
            // Lenient recovery stays on the general block decoder, as in
            // `decode_baseline_planes`.
            if !self.lenient && runs.is_empty() {
                let total_blocks: usize = mcus_x * strip_count * blocks_per_mcu;
                for (slot, entry) in short_blocks.iter_mut().zip(&mcu_plan) {
                    *slot = DcOnlyTable::for_scan(
                        entry.dc_table,
                        entry.ac_table,
                        total_blocks,
                        entropy.len(),
                    );
                }
            }
            return Ok(Some(RawStreamState {
                layout: StreamLayout::Interleaved,
                plan,
                short_blocks,
                runs,
                idct,
                bit_reader: BitReader::new(entropy),
                mcu_decoder: McuDecoder::new(frame.components.len()),
                mcu_count: 0,
                expected_rst: 0,
                scan_error: false,
                warnings: WarningLog::new(),
                mcus_x,
                total_units: mcus_x * strip_count,
            }));
        }

        // A single scan covering only some components: `decode_raw`'s
        // non-interleaved path owns that malformed-stream behavior.
        Ok(None)
    }

    /// Scratch for one strip of each component. Pre-filled with the 128
    /// midpoint: a single-component scan leaves the MCU padding columns
    /// beyond its encoded blocks undecoded, and `decode_raw` reads 128 there.
    pub(crate) fn raw_stream_scratch(geometry: &RawGeometry) -> Result<Vec<Vec<u8>>> {
        geometry
            .components
            .iter()
            .map(|c| try_filled_vec(c.padded_width * c.rows_per_strip, 128u8, "raw strip"))
            .collect()
    }

    /// Resolve quantization tables, Huffman tables, and restart interval once
    /// for a streamed scan.
    pub(super) fn raw_stream_resolve_tables<'b>(
        &'b self,
        state: &RawStreamState<'a>,
        components: &[RawComponentGeometry],
    ) -> Result<ResolvedStripTables<'b>> {
        let quant_tables: [&'b QuantTable; 4] = self.raw_strip_quant_tables()?;
        match state.layout {
            StreamLayout::Interleaved => {
                let mut resolved: [Option<(&'b HuffmanTable, &'b HuffmanTable)>; 4] = [None; 4];
                for (slot, plan) in resolved
                    .iter_mut()
                    .zip(state.plan.iter())
                    .take(components.len())
                {
                    *slot = Some((
                        Self::resolve_table(&self.metadata.dc_huffman_tables, plan.dc_table, "DC")?,
                        Self::resolve_table(&self.metadata.ac_huffman_tables, plan.ac_table, "AC")?,
                    ));
                }
                let first: (&'b HuffmanTable, &'b HuffmanTable) = resolved[0]
                    .ok_or_else(|| JpegError::CorruptData(String::from("missing Huffman plan")))?;
                Ok(ResolvedStripTables {
                    quant_tables,
                    huffman: resolved.map(|slot| slot.unwrap_or(first)),
                    restart_interval: self.metadata.restart_interval as u32,
                })
            }
            StreamLayout::SingleComponent { .. } => {
                let scan_info: &ScanInfo = self.metadata.scans.first().ok_or_else(|| {
                    JpegError::CorruptData(String::from("single-component frame has no scan"))
                })?;
                let plan: ComponentPlan = state.plan[0];
                let pair: (&'b HuffmanTable, &'b HuffmanTable) = (
                    Self::resolve_table(&scan_info.dc_huffman_tables, plan.dc_table, "DC")?,
                    Self::resolve_table(&scan_info.ac_huffman_tables, plan.ac_table, "AC")?,
                );
                Ok(ResolvedStripTables {
                    quant_tables,
                    huffman: [pair; 4],
                    restart_interval: scan_info.restart_interval as u32,
                })
            }
        }
    }

    /// Decode iMCU row `strip` into `scratch` (one buffer per component, each
    /// `padded_width * rows_per_strip`). Strips must be requested in order.
    pub(crate) fn raw_stream_strip(
        &self,
        state: &mut RawStreamState<'a>,
        geometry: &RawGeometry,
        strip: usize,
        scratch: &mut [Vec<u8>],
    ) -> Result<()> {
        let tables: ResolvedStripTables<'_> =
            self.raw_stream_resolve_tables(state, &geometry.components)?;
        self.raw_stream_strip_with_tables(state, &geometry.components, &tables, strip, scratch)
    }

    /// Component-slice variant of [`Self::raw_stream_strip`] using tables
    /// resolved once per scan (`strip_output.rs`).
    pub(super) fn raw_stream_strip_with_tables(
        &self,
        state: &mut RawStreamState<'a>,
        components: &[RawComponentGeometry],
        tables: &ResolvedStripTables<'_>,
        strip: usize,
        scratch: &mut [Vec<u8>],
    ) -> Result<()> {
        // Every block lands inside its component's strip because
        // `block_x + 8 <= padded_width` and `block_y + 8 <= rows_per_strip`.
        // `idct_block_with_layout` checks each write anyway; checking `components`
        // here, against this state's own MCU count, turns a caller that built
        // `components` elsewhere into one error up front rather than a panic in
        // the 128-fill slices below or a misplaced block.
        let is_geometry_consistent: bool = scratch.len() == components.len()
            && components.len() <= 4
            && components
                .iter()
                .zip(scratch.iter())
                .all(|(c, buf)| comp_strips_match(c, state.mcus_x, 1, buf.len()))
            && match state.layout {
                StreamLayout::SingleComponent {
                    encoded_blocks_x, ..
                } => {
                    components.len() == 1
                        && encoded_blocks_x
                            .checked_mul(8)
                            .is_some_and(|w| w <= components[0].padded_width)
                }
                StreamLayout::Interleaved => true,
            };
        if !is_geometry_consistent {
            return Err(JpegError::Unsupported(String::from(
                "raw strip scratch does not match the frame geometry",
            )));
        }
        match state.layout {
            StreamLayout::Interleaved => {
                if self.lenient {
                    self.raw_stream_interleaved_row::<true>(
                        state, components, strip, scratch, tables,
                    )
                } else {
                    self.raw_stream_interleaved_row::<false>(
                        state, components, strip, scratch, tables,
                    )
                }
            }
            StreamLayout::SingleComponent {
                encoded_blocks_x,
                encoded_blocks_y,
            } => self.raw_stream_single_component_row(
                state,
                &components[0],
                strip..strip + 1,
                &mut scratch[0],
                tables,
                encoded_blocks_x,
                encoded_blocks_y,
            ),
        }
    }

    /// Decode `strips` of a single-component scan directly into a caller
    /// destination slice (`padded_width * rows_per_strip` for each of them)
    /// using scan tables resolved once per scan, avoiding both an intermediate
    /// strip allocation and a strip-to-output copy on aligned grayscale images.
    pub(super) fn raw_stream_single_component_into_with_tables(
        &self,
        state: &mut RawStreamState<'a>,
        comp: &RawComponentGeometry,
        tables: &ResolvedStripTables<'_>,
        strips: Range<usize>,
        dst: &mut [u8],
    ) -> Result<()> {
        let StreamLayout::SingleComponent {
            encoded_blocks_x,
            encoded_blocks_y,
        } = state.layout
        else {
            return Err(JpegError::Unsupported(String::from(
                "raw_stream_single_component_into_with_tables requires a single-component scan",
            )));
        };
        let is_geometry_consistent: bool =
            comp_strips_match(comp, state.mcus_x, strips.len(), dst.len())
                && encoded_blocks_x
                    .checked_mul(8)
                    .is_some_and(|w| w <= comp.padded_width);
        if !is_geometry_consistent {
            return Err(JpegError::Unsupported(String::from(
                "raw strip destination does not match the frame geometry",
            )));
        }
        self.raw_stream_single_component_row(
            state,
            comp,
            strips,
            dst,
            tables,
            encoded_blocks_x,
            encoded_blocks_y,
        )
    }

    /// One MCU row of an interleaved scan, as `decode_baseline_planes` walks
    /// it: its fast path when strict (restart resync consulted), its general
    /// path when lenient (plain restart reset, concealed blocks, grayed
    /// segments; P4-270).
    ///
    /// `LENIENT` is `self.lenient` as a constant, so the strict instance is
    /// compiled without the recovery branches, as `decode_baseline_planes`'
    /// strict fast path is. With them in the loop, the strips were 7.7% slower
    /// than `decode_raw` on a 4K 4:2:0 photo in an LTO build (P4-271).
    fn raw_stream_interleaved_row<const LENIENT: bool>(
        &self,
        state: &mut RawStreamState<'a>,
        components: &[RawComponentGeometry],
        mcu_y: usize,
        scratch: &mut [Vec<u8>],
        tables: &ResolvedStripTables<'_>,
    ) -> Result<()> {
        /// What the block loop needs to know about one component.
        #[derive(Clone, Copy)]
        struct ComponentBlocks<'t> {
            horizontal: usize,
            vertical: usize,
            dc_predictor: usize,
            dc_table: &'t HuffmanTable,
            ac_table: &'t HuffmanTable,
            quant: &'t [u16; 64],
            idct: IdctLayout,
            short_blocks: Option<&'t DcOnlyTable>,
        }

        let restart_interval: u32 = tables.restart_interval;
        let mcus_x: usize = state.mcus_x;
        let total_units: usize = state.total_units;
        let short_blocks: &[Option<DcOnlyTable>; 4] = &state.short_blocks;
        let blocks: [ComponentBlocks<'_>; 4] = core::array::from_fn(|index| {
            let (horizontal, vertical): (usize, usize) = components
                .get(index)
                .map_or((0, 0), |c| (c.horizontal_sampling, c.vertical_sampling));
            ComponentBlocks {
                horizontal,
                vertical,
                dc_predictor: state.plan[index].dc_predictor,
                dc_table: tables.huffman[index].0,
                ac_table: tables.huffman[index].1,
                quant: &tables.quant_tables[index].values,
                idct: state.idct[index],
                short_blocks: short_blocks[index].as_ref(),
            }
        });
        let count: usize = components.len().min(4);
        let mut first_mcu: usize = 0;
        if let Some(runs) = state.runs.first_mut() {
            let components: [RunComponent<'_>; 4] = blocks.map(|component| RunComponent {
                horizontal: component.horizontal,
                vertical: component.vertical,
                dc_predictor: component.dc_predictor,
                quant: component.quant,
                idct: component.idct,
            });
            let cursor = ScanCursor {
                reader: &mut state.bit_reader,
                mcu_decoder: &mut state.mcu_decoder,
                mcu_count: &mut state.mcu_count,
                restart_interval,
            };
            let components: &[RunComponent<'_>] = &components[..count];
            let row = RowRun {
                decoder: self,
                scan: runs,
                cursor,
                mcus: mcus_x,
                mcu_y: 0,
                components,
                planes: &mut *scratch,
            };
            first_mcu = row.decode()?;
            if first_mcu == mcus_x {
                return Ok(());
            }
        }
        let blocks: &[ComponentBlocks<'_>] = &blocks[..count];
        let warnings: &mut WarningLog = &mut state.warnings;
        let expected_rst: &mut u8 = &mut state.expected_rst;

        // The reader, the predictors and the counter are locals for the row,
        // as they are in `decode_baseline_planes`. Behind `state`, each block
        // has to store and reload them: smooth 4:4:4 images, whose blocks are
        // mostly table hits, decoded 21% slower than into whole planes (P4-218).
        let mut bit_reader: BitReader<'a> =
            core::mem::replace(&mut state.bit_reader, BitReader::new(&[]));
        let mut mcu_decoder: McuDecoder = state.mcu_decoder.clone();
        let mut mcu_count: u32 = state.mcu_count;

        let mut decode_row = || -> Result<()> {
            let mut coeffs: [i16; 64] = [0i16; 64];
            for mcu_x in first_mcu..mcus_x {
                if restart_interval > 0
                    && mcu_count > 0
                    && mcu_count.is_multiple_of(restart_interval)
                {
                    // Lenient decodes reset without consulting the strategy, as
                    // `decode_baseline_planes`' general path does (P4-270).
                    if !LENIENT && self.resync_strategy.borrow().is_some() {
                        let mut strategy = self.resync_strategy.borrow_mut();
                        Self::apply_resync(&mut bit_reader, expected_rst, &mut strategy)?;
                    } else {
                        bit_reader.reset();
                    }
                    mcu_decoder.reset();
                }

                let mut mcu_error: bool = false;
                // Once a segment has run short, every MCU up to the next restart
                // marker is left zero, so it decodes as mid-gray (jdhuff.c:787-799;
                // P4-254). Strict decodes have already refused it.
                let segment_short: bool = LENIENT && bit_reader.insufficient_data();

                for (component, plane) in blocks.iter().zip(scratch.iter_mut()) {
                    for v in 0..component.vertical {
                        for h in 0..component.horizontal {
                            let decode_result: Result<bool> = if segment_short {
                                coeffs = [0i16; 64];
                                Ok(false)
                            } else {
                                mcu_decoder.decode_block_with_lookup(
                                    &mut bit_reader,
                                    component.dc_predictor,
                                    component.dc_table,
                                    component.ac_table,
                                    &mut coeffs,
                                    component.short_blocks,
                                )
                            };
                            let dc_only: bool = match decode_result {
                                Ok(dc_only) => dc_only,
                                Err(e) if LENIENT => {
                                    coeffs = [0i16; 64];
                                    if !mcu_error {
                                        warnings.huffman_error(mcu_x, mcu_y, &e);
                                        mcu_error = true;
                                    }
                                    mcu_decoder.reset();
                                    false
                                }
                                Err(e) => return Err(short_segment_error(&bit_reader, e)),
                            };

                            self.idct_block_with_layout(
                                &coeffs,
                                component.quant,
                                plane,
                                component.idct.offset(mcu_x * component.horizontal + h, v),
                                &component.idct,
                                dc_only,
                            )?;
                        }
                    }
                }

                // This MCU read past the end of its segment (djpeg's
                // JWRN_HIT_MARKER): refused in strict mode, reported once in
                // lenient mode, where the rest of the segment decodes gray.
                if !segment_short && bit_reader.insufficient_data() {
                    if !LENIENT {
                        return Err(JpegError::UnexpectedEof);
                    }
                    warnings.truncated(mcu_count as usize, total_units);
                }
                mcu_count += 1;
            }
            Ok(())
        };
        let result: Result<()> = decode_row();
        state.bit_reader = bit_reader;
        state.mcu_decoder = mcu_decoder;
        state.mcu_count = mcu_count;
        result
    }

    /// The block rows of iMCU rows `strips` of a single-component scan, as
    /// `decode_non_interleaved_baseline_planes` walks them.
    #[allow(clippy::too_many_arguments)]
    fn raw_stream_single_component_row(
        &self,
        state: &mut RawStreamState<'a>,
        comp: &RawComponentGeometry,
        strips: Range<usize>,
        scratch: &mut [u8],
        tables: &ResolvedStripTables<'_>,
        encoded_blocks_x: usize,
        encoded_blocks_y: usize,
    ) -> Result<()> {
        let (dc_table, ac_table): (&HuffmanTable, &HuffmanTable) = tables.huffman[0];
        let qt_values: &[u16; 64] = &tables.quant_tables[0].values;
        let restart_interval: u32 = tables.restart_interval;
        let stride: usize = comp.padded_width;
        let bs: usize = 8;
        let idct: IdctLayout = state.idct[0];
        let total_units: usize = state.total_units;
        let short_blocks: Option<&DcOnlyTable> = state.short_blocks[0].as_ref();
        let mut runs: Option<&mut ScanRuns> = state.runs.first_mut();
        let component = RunComponent {
            horizontal: 1,
            vertical: 1,
            dc_predictor: 0,
            quant: qt_values,
            idct,
        };
        let warnings: &mut WarningLog = &mut state.warnings;
        let expected_rst: &mut u8 = &mut state.expected_rst;
        let scan_error: &mut bool = &mut state.scan_error;

        // Locals for the strip, as in `raw_stream_interleaved_row`.
        let mut bit_reader: BitReader<'a> =
            core::mem::replace(&mut state.bit_reader, BitReader::new(&[]));
        let mut mcu_decoder: McuDecoder = state.mcu_decoder.clone();
        let mut mcu_count: u32 = state.mcu_count;

        let mut decode_rows = || -> Result<()> {
            let mut coeffs: [i16; 64] = [0i16; 64];
            for v in 0..strips.len() * comp.vertical_sampling {
                let by: usize = strips.start * comp.vertical_sampling + v;
                if by >= encoded_blocks_y {
                    // Past the last encoded block row (MCU padding): the 128
                    // `decode_raw` pre-fills. An earlier strip left its samples
                    // here, so the rows are reset rather than assumed.
                    scratch[v * bs * stride..(v + 1) * bs * stride].fill(128);
                    continue;
                }
                let mut first_block: usize = 0;
                if let Some(runs) = runs.as_deref_mut() {
                    let cursor = ScanCursor {
                        reader: &mut bit_reader,
                        mcu_decoder: &mut mcu_decoder,
                        mcu_count: &mut mcu_count,
                        restart_interval,
                    };
                    let row = RowRun {
                        decoder: self,
                        scan: runs,
                        cursor,
                        mcus: encoded_blocks_x,
                        mcu_y: v,
                        components: &[component],
                        planes: &mut [&mut *scratch],
                    };
                    first_block = row.decode()?;
                }
                for bx in first_block..encoded_blocks_x {
                    if restart_interval > 0
                        && mcu_count > 0
                        && mcu_count.is_multiple_of(restart_interval)
                    {
                        if self.resync_strategy.borrow().is_some() {
                            let mut strategy = self.resync_strategy.borrow_mut();
                            Self::apply_resync(&mut bit_reader, expected_rst, &mut strategy)?;
                        } else {
                            bit_reader.reset();
                        }
                        mcu_decoder.reset();
                    }

                    let segment_short: bool = bit_reader.insufficient_data();
                    let decode_result: Result<bool> = if segment_short {
                        coeffs = [0i16; 64];
                        Ok(false)
                    } else {
                        mcu_decoder.decode_block_with_lookup(
                            &mut bit_reader,
                            0,
                            dc_table,
                            ac_table,
                            &mut coeffs,
                            short_blocks,
                        )
                    };
                    let dc_only: bool = match decode_result {
                        Ok(dc_only) => dc_only,
                        Err(e) if self.lenient => {
                            coeffs = [0i16; 64];
                            if !*scan_error {
                                warnings.huffman_error(bx, by, &e);
                                *scan_error = true;
                            }
                            mcu_decoder.reset();
                            false
                        }
                        Err(e) => return Err(short_segment_error(&bit_reader, e)),
                    };

                    self.idct_block_with_layout(
                        &coeffs,
                        qt_values,
                        scratch,
                        idct.offset(bx, v),
                        &idct,
                        dc_only,
                    )?;

                    if !segment_short && bit_reader.insufficient_data() {
                        if !self.lenient {
                            return Err(JpegError::UnexpectedEof);
                        }
                        warnings.truncated(mcu_count as usize, total_units);
                    }
                    mcu_count += 1;
                }
            }
            Ok(())
        };
        let result: Result<()> = decode_rows();
        state.bit_reader = bit_reader;
        state.mcu_decoder = mcu_decoder;
        state.mcu_count = mcu_count;
        result
    }

    /// Every component's quantization table, as `decode_raw` resolves them,
    /// in a fixed array (frames have at most four components, P4-56) so a
    /// strip allocates nothing for them. Unused slots repeat the first table.
    fn raw_strip_quant_tables(&self) -> Result<[&QuantTable; 4]> {
        let components: &[ComponentInfo] = &self.metadata.frame.components;
        let mut tables: [Option<&QuantTable>; 4] = [None; 4];
        for (slot, comp) in tables.iter_mut().zip(components.iter()) {
            *slot = Some(
                self.metadata.quant_tables[comp.quant_table_index as usize]
                    .as_ref()
                    .ok_or_else(|| {
                        JpegError::CorruptData(format!(
                            "missing quant table {}",
                            comp.quant_table_index
                        ))
                    })?,
            );
        }
        let first: &QuantTable = tables[0]
            .ok_or_else(|| JpegError::CorruptData(String::from("frame has no components")))?;
        Ok(tables.map(|slot| slot.unwrap_or(first)))
    }

    /// Stray bytes the marker walk skipped. The strip reader reports them as
    /// `ExtraneousData` after the entropy warnings, where
    /// `decode_raw_with_warnings` puts them.
    pub(crate) fn raw_strip_extraneous_bytes(&self) -> usize {
        self.metadata.extraneous_bytes
    }
}

use super::color::IdctLayout;
use super::run_rows::{RowRun, RunComponent, ScanCursor, ScanRuns};
use super::Decoder;
use crate::common::error::{DecodeWarning, JpegError, Result, MAX_DECODE_WARNINGS};
use crate::common::huffman_table::HuffmanTable;
use crate::common::layout::checked_span;
use crate::common::quant_table::QuantTable;
use crate::common::try_alloc::{try_filled_vec, try_zeroed_bytes};
use crate::common::types::{FrameHeader, MAX_COMPONENTS};
use crate::decode::bitstream::{short_segment_error, BitReader};
use crate::decode::entropy::{self, McuDecoder};
use crate::decode::huffman::{check_dc_tables, DcOnlyTable};
use crate::decode::marker::ScanInfo;
use alloc::{format, string::ToString, vec::Vec};

/// A lenient decode's warnings, holding at most [`MAX_DECODE_WARNINGS`]
/// Huffman errors and counting the rest (P4-215, #641). Without the cap a
/// stream corrupt everywhere recorded one heap string per MCU.
pub(super) struct WarningLog {
    warnings: Vec<DecodeWarning>,
    huffman_recorded: usize,
    huffman_suppressed: usize,
}

impl WarningLog {
    pub(super) fn new() -> Self {
        Self {
            warnings: Vec::new(),
            huffman_recorded: 0,
            huffman_suppressed: 0,
        }
    }

    /// Records a Huffman error, or only counts it once the cap is reached —
    /// before building its message, so a suppressed warning allocates nothing.
    pub(super) fn huffman_error(&mut self, mcu_x: usize, mcu_y: usize, error: &JpegError) {
        if self.huffman_recorded < MAX_DECODE_WARNINGS {
            self.warnings.push(DecodeWarning::HuffmanError {
                mcu_x,
                mcu_y,
                message: error.to_string(),
            });
            self.huffman_recorded += 1;
        } else {
            self.huffman_suppressed = self.huffman_suppressed.saturating_add(1);
        }
    }

    /// Records a warning that occurs at most once per decode; never suppressed.
    fn once(&mut self, warning: DecodeWarning) {
        self.warnings.push(warning);
    }

    /// Records `TruncatedData` for the first entropy segment that runs short.
    /// A later one, after a restart marker resumed decoding, adds nothing, so
    /// the warning stays at most once per decode (P4-254).
    pub(super) fn truncated(&mut self, decoded_mcus: usize, total_mcus: usize) {
        if !self
            .warnings
            .iter()
            .any(|w| matches!(w, DecodeWarning::TruncatedData { .. }))
        {
            self.once(DecodeWarning::TruncatedData {
                decoded_mcus,
                total_mcus,
            });
        }
    }

    pub(super) fn finish(mut self) -> Vec<DecodeWarning> {
        if self.huffman_suppressed > 0 {
            self.warnings.push(DecodeWarning::WarningsSuppressed {
                count: self.huffman_suppressed,
            });
        }
        self.warnings
    }
}

impl<'a> Decoder<'a> {
    /// Decode baseline (single-scan) into component planes.
    /// Returns component planes and any warnings (in lenient mode).
    /// `mcu_row_range`: optional (start, end) MCU row range for IDCT skip optimization.
    /// When set, only MCU rows in [start, end) get IDCT; planes are sized for this range only.
    pub(super) fn decode_baseline_planes(
        &self,
        frame: &FrameHeader,
        quant_tables: &[&QuantTable],
        num_components: usize,
        mcus_x: usize,
        mcus_y: usize,
        comp_block_sizes: &[usize],
    ) -> Result<(Vec<Vec<u8>>, Vec<DecodeWarning>)> {
        // P4-58: the incremental reader decodes the planes itself from a
        // sliding input window and injects them here, so everything
        // downstream (upsample, colour convert, crop, overrides) is the
        // one existing pipeline rather than a parallel copy. Injection
        // happens before the non-interleaved routing on purpose — the
        // stream eligibility check already guaranteed the interleaved
        // path, and the planes are complete either way.
        if let Some(planes) = self.prefilled_baseline_planes.borrow_mut().take() {
            // Injected geometry must match what this call computed — a
            // future second injection site with different scale/crop
            // state should fail loudly, not index a mis-sized plane.
            debug_assert_eq!(planes.len(), frame.components.len());
            for (ci, (plane, comp)) in planes.iter().zip(frame.components.iter()).enumerate() {
                debug_assert_eq!(
                    plane.len(),
                    mcus_x
                        * comp.horizontal_sampling as usize
                        * comp_block_sizes[ci]
                        * mcus_y
                        * comp.vertical_sampling as usize
                        * comp_block_sizes[ci],
                    "prefilled plane {ci} geometry mismatch"
                );
            }
            return Ok((planes, Vec::new()));
        }
        let scan = &self.metadata.scan;

        // Non-interleaved baseline: each SOS has a single component. A grayscale
        // image still uses this one-block raster semantics even when the SOF
        // sampling factors are not 1x1.
        if self.metadata.scans.len() > 1 || scan.components.len() == 1 {
            return self.decode_non_interleaved_baseline_planes(
                frame,
                quant_tables,
                num_components,
                mcus_x,
                mcus_y,
                comp_block_sizes,
            );
        }

        let block_size: usize = comp_block_sizes[0]; // min (luma) block size for MCU row range

        // Determine MCU row range for IDCT
        let (mcu_y_start, mcu_y_end) = self.mcu_row_range(mcus_y, block_size, frame);

        // Allocate component planes (full MCU-aligned size, zero-filled).
        let mut component_planes: Vec<Vec<u8>> = frame
            .components
            .iter()
            .enumerate()
            .map(|(ci, comp)| {
                let comp_w = mcus_x * comp.horizontal_sampling as usize * comp_block_sizes[ci];
                let comp_h = mcus_y * comp.vertical_sampling as usize * comp_block_sizes[ci];
                let size: usize = checked_span(&[comp_w, comp_h], "baseline component plane")?;
                // P4-209: frame-geometry sized, so refusal must be an error.
                try_zeroed_bytes(size, "baseline component plane")
            })
            .collect::<Result<Vec<Vec<u8>>>>()?;

        let mcu_plan = entropy::resolve_mcu_plan(
            frame,
            scan,
            &self.metadata.dc_huffman_tables,
            &self.metadata.ac_huffman_tables,
        )?;
        // Malformed single-scan JPEG where SOS omits some frame components
        // would leave `mcu_plan` shorter than frame.components; reject so
        // the per-component indexing below can't OOB-panic.
        if mcu_plan.len() < frame.components.len() {
            return Err(JpegError::CorruptData(format!(
                "SOS references {} components but frame has {}",
                mcu_plan.len(),
                frame.components.len()
            )));
        }

        let entropy_data = &self.raw_data[self.metadata.entropy_data_offset..];
        let blocks_per_mcu: usize = mcu_plan.iter().map(|plan| plan.num_blocks).sum();
        let total_blocks = mcus_x * mcus_y * blocks_per_mcu;
        let full_scan = !self.lenient && mcu_y_start == 0 && mcu_y_end == mcus_y;
        // Keep the small layout records contiguous, separate from the
        // 512-byte short-block tables. Neither needs a heap allocation.
        let mut short_blocks: [Option<DcOnlyTable>; MAX_COMPONENTS] = Default::default();
        let mut runs: Option<Vec<ScanRuns>> = self.scan_runs(
            mcu_plan.iter().map(|plan| (plan.dc_table, plan.ac_table)),
            blocks_per_mcu,
            mcus_x,
            entropy_data.len(),
        );
        if full_scan && runs.is_none() {
            for (slot, plan) in short_blocks.iter_mut().zip(&mcu_plan) {
                *slot = DcOnlyTable::for_scan(
                    plan.dc_table,
                    plan.ac_table,
                    total_blocks,
                    entropy_data.len(),
                );
            }
        }

        #[derive(Clone, Copy)]
        struct CompLayout<'a> {
            h_blocks: usize,
            v_blocks: usize,
            idct: IdctLayout,
            short_blocks: Option<&'a DcOnlyTable>,
        }
        let layout_for = |ci: usize| -> Result<CompLayout<'_>> {
            let comp = &frame.components[ci];
            let h_blocks = comp.horizontal_sampling as usize;
            let size = comp_block_sizes[ci];
            Ok(CompLayout {
                h_blocks,
                v_blocks: comp.vertical_sampling as usize,
                idct: IdctLayout::new(size, mcus_x * h_blocks * size)?,
                short_blocks: short_blocks[ci].as_ref(),
            })
        };
        // A frame has 1..=MAX_COMPONENTS components. Seed the array with
        // the first valid layout so no uninitialized slot is ever exposed.
        let mut layouts = [layout_for(0)?; MAX_COMPONENTS];
        let comp_layouts = &mut layouts[..frame.components.len()];
        for (ci, layout) in comp_layouts.iter_mut().enumerate().skip(1) {
            *layout = layout_for(ci)?;
        }

        let mut run_components = [RunComponent {
            horizontal: 0,
            vertical: 0,
            dc_predictor: 0,
            quant: &quant_tables[0].values,
            idct: comp_layouts[0].idct,
        }; MAX_COMPONENTS];
        let run_components: &mut [RunComponent<'_>] = &mut run_components[..comp_layouts.len()];
        for (ci, (component, layout)) in run_components.iter_mut().zip(&*comp_layouts).enumerate() {
            *component = RunComponent {
                horizontal: layout.h_blocks,
                vertical: layout.v_blocks,
                dc_predictor: mcu_plan[ci].comp_idx,
                quant: &quant_tables[ci].values,
                idct: layout.idct,
            };
        }

        let mut bit_reader = BitReader::new(entropy_data);
        let mut mcu_decoder = McuDecoder::new(num_components);
        let mut mcu_count: u32 = 0;
        let mut coeffs = [0i16; 64];
        let mut warnings: WarningLog = WarningLog::new();
        let total_mcus = mcus_x * mcus_y;
        // The MCUs of a row that are nothing out of the ordinary; how many.
        macro_rules! first_mcus {
            ($mcu_y:expr, $planes:expr) => {
                match runs.as_mut().and_then(|runs| runs.first_mut()) {
                    None => 0,
                    Some(runs) => {
                        let cursor = ScanCursor {
                            reader: &mut bit_reader,
                            mcu_decoder: &mut mcu_decoder,
                            mcu_count: &mut mcu_count,
                            restart_interval: u32::from(self.metadata.restart_interval),
                        };
                        let row = RowRun {
                            decoder: self,
                            scan: runs,
                            cursor,
                            mcus: mcus_x,
                            mcu_y: $mcu_y,
                            components: run_components,
                            planes: $planes,
                        };
                        row.decode()?
                    }
                }
            };
        }

        // Strict decoding of every MCU row, including horizontal crops.
        // Partial row ranges and lenient error recovery use the loop below.
        if full_scan {
            let restart_interval: u32 = self.metadata.restart_interval as u32;
            let mut expected_rst: u8 = 0;
            for mcu_y in 0..mcus_y {
                let first_mcu: usize = first_mcus!(mcu_y, &mut component_planes[..]);
                for mcu_x in first_mcu..mcus_x {
                    if restart_interval > 0
                        && mcu_count > 0
                        && mcu_count.is_multiple_of(restart_interval)
                    {
                        if self.resync_strategy.borrow().is_some() {
                            let mut strat_ref = self.resync_strategy.borrow_mut();
                            Self::apply_resync(&mut bit_reader, &mut expected_rst, &mut strat_ref)?;
                        } else {
                            bit_reader.reset();
                        }
                        mcu_decoder.reset();
                    }

                    for (comp_idx, layout) in comp_layouts.iter().enumerate() {
                        let qt_values: &[u16; 64] = &quant_tables[comp_idx].values;
                        let plan = &mcu_plan[comp_idx];

                        for v in 0..layout.v_blocks {
                            for h in 0..layout.h_blocks {
                                let dc_only = mcu_decoder
                                    .decode_block_with_lookup(
                                        &mut bit_reader,
                                        plan.comp_idx,
                                        plan.dc_table,
                                        plan.ac_table,
                                        &mut coeffs,
                                        layout.short_blocks,
                                    )
                                    .map_err(|e| short_segment_error(&bit_reader, e))?;

                                let dst_offset = layout.idct.offset(
                                    mcu_x * layout.h_blocks + h,
                                    mcu_y * layout.v_blocks + v,
                                );

                                self.idct_block_with_layout(
                                    &coeffs,
                                    qt_values,
                                    &mut component_planes[comp_idx],
                                    dst_offset,
                                    &layout.idct,
                                    dc_only,
                                )?;
                            }
                        }
                    }

                    // This MCU read past the end of its entropy-coded
                    // segment: djpeg's JWRN_HIT_MARKER, refused here (P4-254).
                    if bit_reader.insufficient_data() {
                        return Err(JpegError::UnexpectedEof);
                    }
                    mcu_count += 1;
                }
            }
        } else {
            // General path: lenient mode with error recovery + crop support
            for mcu_y in 0..mcus_y {
                // Rows outside of a crop are decoded but not transformed.
                let is_wanted: bool = mcu_y >= mcu_y_start && mcu_y < mcu_y_end;
                let planes: &mut [Vec<u8>] = if is_wanted {
                    &mut component_planes
                } else {
                    &mut []
                };
                let first_mcu: usize = first_mcus!(mcu_y, planes);
                for mcu_x in first_mcu..mcus_x {
                    if self.metadata.restart_interval > 0
                        && mcu_count > 0
                        && mcu_count.is_multiple_of(self.metadata.restart_interval as u32)
                    {
                        bit_reader.reset();
                        mcu_decoder.reset();
                    }

                    let mut mcu_error = false;
                    // Once the segment has run short, every MCU up to the next
                    // restart marker is left zero, so it decodes as mid-grey
                    // (`decode_mcu`, jdhuff.c:787-799; P4-254).
                    let segment_short: bool = bit_reader.insufficient_data();

                    for (comp_idx, layout) in comp_layouts.iter().enumerate() {
                        let qt_values = &quant_tables[comp_idx].values;
                        let plan = &mcu_plan[comp_idx];

                        for v in 0..layout.v_blocks {
                            for h in 0..layout.h_blocks {
                                let decode_result = if segment_short {
                                    coeffs = [0i16; 64];
                                    Ok(())
                                } else {
                                    mcu_decoder.decode_block(
                                        &mut bit_reader,
                                        plan.comp_idx,
                                        plan.dc_table,
                                        plan.ac_table,
                                        &mut coeffs,
                                    )
                                };

                                match decode_result {
                                    Ok(()) => {}
                                    Err(e) if self.lenient => {
                                        coeffs = [0i16; 64];
                                        if !mcu_error {
                                            warnings.huffman_error(mcu_x, mcu_y, &e);
                                            mcu_error = true;
                                        }
                                        mcu_decoder.reset();
                                    }
                                    Err(e) => return Err(short_segment_error(&bit_reader, e)),
                                }

                                if mcu_y >= mcu_y_start && mcu_y < mcu_y_end {
                                    let dst_offset = layout.idct.offset(
                                        mcu_x * layout.h_blocks + h,
                                        mcu_y * layout.v_blocks + v,
                                    );

                                    self.idct_block_with_layout(
                                        &coeffs,
                                        qt_values,
                                        &mut component_planes[comp_idx],
                                        dst_offset,
                                        &layout.idct,
                                        false, // General decode, AC contents unknown.
                                    )?;
                                }
                            }
                        }
                    }

                    // This MCU read past the end of its segment (djpeg's
                    // JWRN_HIT_MARKER): refused in strict mode, reported once
                    // in lenient mode, where the rest of the segment greys.
                    if !segment_short && bit_reader.insufficient_data() {
                        if !self.lenient {
                            return Err(JpegError::UnexpectedEof);
                        }
                        warnings.truncated(mcu_count as usize, total_mcus);
                    }
                    mcu_count += 1;
                }
            }
        }

        Ok((component_planes, warnings.finish()))
    }

    /// Decode non-interleaved baseline JPEG (multiple SOS markers, one component per scan).
    ///
    /// Each SOS contains a single component with full DC+AC coefficients (ss=0, se=63).
    /// The MCU for a non-interleaved scan is a single 8x8 block, and blocks are
    /// iterated in raster order: blocks_x * blocks_y total blocks per scan.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_non_interleaved_baseline_planes(
        &self,
        frame: &FrameHeader,
        quant_tables: &[&QuantTable],
        _num_components: usize,
        mcus_x: usize,
        mcus_y: usize,
        comp_block_sizes: &[usize],
    ) -> Result<(Vec<Vec<u8>>, Vec<DecodeWarning>)> {
        // Allocate component planes (full MCU-aligned size), pre-filled with the
        // level-shift midpoint 128 (CENTERJSAMPLE). Any sample not overwritten by
        // a decoded IDCT — a component that no scan ever covers, or MCU-alignment
        // padding blocks past the encoded edge — must equal what libjpeg-turbo
        // produces there: the IDCT of all-zero coefficients, i.e. `0 + 128`, NOT
        // 0. (P4-22: a zero-init left a never-scanned luma component at Y=0,
        // decoding a flat 4:4:4 stream to RGB (178,0,0) where djpeg yields
        // (255,52,54) — a both-arch divergence of 128.)
        let mut component_planes: Vec<Vec<u8>> = frame
            .components
            .iter()
            .enumerate()
            .map(|(ci, comp)| {
                let comp_w: usize =
                    mcus_x * comp.horizontal_sampling as usize * comp_block_sizes[ci];
                let comp_h: usize = mcus_y * comp.vertical_sampling as usize * comp_block_sizes[ci];
                let size: usize = checked_span(&[comp_w, comp_h], "baseline component plane")?;
                try_filled_vec(size, 128u8, "baseline component plane")
            })
            .collect::<Result<Vec<Vec<u8>>>>()?;

        // Process each scan independently
        let mut warnings: WarningLog = WarningLog::new();
        let scans: &[ScanInfo] = &self.metadata.scans;
        for (scan_index, scan_info) in scans.iter().enumerate() {
            let scan = &scan_info.header;

            // Each non-interleaved scan should have exactly 1 component
            if scan.components.len() != 1 {
                return Err(JpegError::CorruptData(format!(
                    "non-interleaved baseline scan has {} components, expected 1",
                    scan.components.len()
                )));
            }

            let scan_comp = &scan.components[0];

            // Find the frame component index for this scan's component
            let comp_idx: usize = frame
                .components
                .iter()
                .position(|fc| fc.id == scan_comp.component_id)
                .ok_or_else(|| {
                    JpegError::CorruptData(format!(
                        "scan references unknown component id {}",
                        scan_comp.component_id
                    ))
                })?;

            let comp = &frame.components[comp_idx];
            let h_samp: usize = comp.horizontal_sampling as usize;
            let v_samp: usize = comp.vertical_sampling as usize;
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

            // For non-interleaved scans, the number of encoded blocks is based on
            // the component's actual sample dimensions (JPEG spec ITU T.81 A.2.3):
            //   comp_samples = ceil(image_dim * h_samp / max_h)
            //   encoded_blocks = ceil(comp_samples / 8)
            let comp_width_samples: usize = (frame.width as usize * h_samp).div_ceil(max_h);
            let comp_height_samples: usize = (frame.height as usize * v_samp).div_ceil(max_v);
            let encoded_blocks_x: usize = comp_width_samples.div_ceil(8);
            let encoded_blocks_y: usize = comp_height_samples.div_ceil(8);

            // The plane is allocated based on the interleaved MCU grid,
            // which may have more blocks than the encoded data.
            let plane_blocks_x: usize = mcus_x * h_samp;
            let bs: usize = comp_block_sizes[comp_idx];
            let idct = IdctLayout::new(bs, plane_blocks_x * bs)?;

            // Resolve Huffman tables for this scan
            check_dc_tables(&scan_info.header, &scan_info.dc_huffman_tables, false)?;
            let dc_table: &HuffmanTable =
                Self::resolve_table(&scan_info.dc_huffman_tables, scan_comp.dc_table_index, "DC")?;
            let ac_table: &HuffmanTable =
                Self::resolve_table(&scan_info.ac_huffman_tables, scan_comp.ac_table_index, "AC")?;

            let qt_values: &[u16; 64] = &quant_tables[comp_idx].values;

            let entropy_data: &[u8] = &self.raw_data[scan_info.data_offset..];
            // `entropy_data` includes the later scans. Tables that pay for a
            // large scan are not made for each of many small ones.
            let scan_end: usize = scans
                .get(scan_index + 1)
                .map_or(self.raw_data.len(), |next| next.data_offset);
            let scan_bytes: usize = self
                .raw_data
                .get(scan_info.data_offset..scan_end)
                .map_or(0, <[u8]>::len);
            let mut runs: Option<Vec<ScanRuns>> = self.scan_runs(
                core::iter::once((dc_table, ac_table)),
                1,
                encoded_blocks_x,
                scan_bytes,
            );
            let short_blocks = match runs {
                Some(_) => None,
                None => DcOnlyTable::for_scan(
                    dc_table,
                    ac_table,
                    encoded_blocks_x * encoded_blocks_y,
                    scan_bytes,
                ),
            };
            let run_component = RunComponent {
                horizontal: 1,
                vertical: 1,
                dc_predictor: comp_idx,
                quant: qt_values,
                idct,
            };
            let mut bit_reader: BitReader = BitReader::new(entropy_data);
            // Fresh DC prediction per scan (each non-interleaved scan starts at 0)
            let mut mcu_decoder: McuDecoder = McuDecoder::new(frame.components.len());
            let mut coeffs: [i16; 64] = [0i16; 64];

            let restart_interval: u32 = scan_info.restart_interval as u32;
            let mut mcu_count: u32 = 0;
            let mut expected_rst: u8 = 0;

            // In a non-interleaved scan, each MCU is a single block.
            // Iterate over encoded blocks (may be fewer than plane blocks
            // when image dimensions don't align with the MCU grid).
            // Lenient only: reset this component's plane to the 128 midpoint
            // before decoding the scan. A component covered by an earlier scan
            // (duplicate-component non-interleaved streams, the P4-22 family)
            // would otherwise leak that earlier scan's pixels into any block this
            // scan fails to overwrite under lenient recovery; resetting first
            // makes every un-decoded block read as djpeg's gray fill, never stale
            // prior-scan data, and preserves last-scan-wins for clean re-scans.
            // Strict mode returns `Err` on the first decode error and never
            // produces a partially-overwritten plane, so it needs no reset and
            // stays byte-identical to the pre-P4-23 path.
            if self.lenient {
                component_planes[comp_idx].fill(128);
            }
            let mut scan_error: bool = false;
            let scan_blocks: usize = encoded_blocks_x * encoded_blocks_y;
            for by in 0..encoded_blocks_y {
                let mut first_block: usize = 0;
                if let Some(runs) = runs.as_mut().and_then(|runs| runs.first_mut()) {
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
                        mcu_y: by,
                        components: &[run_component],
                        planes: core::slice::from_mut(&mut component_planes[comp_idx]),
                    };
                    first_block = row.decode()?;
                }
                for bx in first_block..encoded_blocks_x {
                    // Restart interval handling
                    if restart_interval > 0
                        && mcu_count > 0
                        && mcu_count.is_multiple_of(restart_interval)
                    {
                        if self.resync_strategy.borrow().is_some() {
                            let mut strat_ref = self.resync_strategy.borrow_mut();
                            Self::apply_resync(&mut bit_reader, &mut expected_rst, &mut strat_ref)?;
                        } else {
                            bit_reader.reset();
                        }
                        mcu_decoder.reset();
                    }

                    // Decode one 8x8 block, or leave it zero (mid-grey) once
                    // the segment has run short (jdhuff.c:787-799; P4-254).
                    let segment_short: bool = bit_reader.insufficient_data();
                    let decode_result = if segment_short {
                        coeffs = [0i16; 64];
                        Ok(false)
                    } else {
                        mcu_decoder.decode_block_with_lookup(
                            &mut bit_reader,
                            comp_idx,
                            dc_table,
                            ac_table,
                            &mut coeffs,
                            short_blocks.as_ref(),
                        )
                    };
                    let dc_only = match decode_result {
                        Ok(dc_only) => dc_only,
                        // Lenient recovery (P4-23), mirroring the interleaved
                        // general path in `decode_baseline_planes` and libjpeg
                        // `jdhuff`'s "fake a zero" concealment: zero the offending
                        // block (so the IDCT below writes the 128 midpoint), warn
                        // once per scan, reset the DC predictor, and keep decoding
                        // — so a restart interval resyncs at the next RST rather
                        // than discarding the recoverable tail. A corrupt stream
                        // often fragments into spurious non-interleaved scans,
                        // which is how this path is reached. Strict mode still
                        // propagates the error.
                        Err(e) if self.lenient => {
                            coeffs = [0i16; 64];
                            if !scan_error {
                                warnings.huffman_error(bx, by, &e);
                                scan_error = true;
                            }
                            mcu_decoder.reset();
                            false
                        }
                        Err(e) => return Err(short_segment_error(&bit_reader, e)),
                    };

                    // IDCT and store into the component plane
                    self.idct_block_with_layout(
                        &coeffs,
                        qt_values,
                        &mut component_planes[comp_idx],
                        idct.offset(bx, by),
                        &idct,
                        dc_only,
                    )?;

                    // This block read past the end of its segment (djpeg's
                    // JWRN_HIT_MARKER): refused in strict mode, reported once
                    // in lenient mode.
                    if !segment_short && bit_reader.insufficient_data() {
                        if !self.lenient {
                            return Err(JpegError::UnexpectedEof);
                        }
                        warnings.truncated(mcu_count as usize, scan_blocks);
                    }
                    mcu_count += 1;
                }
            }
        }

        Ok((component_planes, warnings.finish()))
    }
}

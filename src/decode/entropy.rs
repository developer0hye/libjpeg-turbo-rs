// libjpeg-turbo-rs: alloc prelude (no_std support, issue #356)
use alloc::sync::Arc;
#[allow(unused_imports)]
use alloc::vec::Vec;
#[allow(unused_imports)]
use alloc::{format, vec};

use crate::common::error::{JpegError, Result};
use crate::common::huffman_table::HuffmanTable;
use crate::common::types::*;
use crate::decode::bitstream::{BitReader, HotBits};
use crate::decode::huffman;

/// Pre-resolved per-component decode plan for the MCU loop.
/// Computed once before decoding starts to avoid repeated lookups and
/// `format!()` allocations in the hot path.
pub struct McuComponentPlan<'a> {
    /// Index into the frame's component list (for DC prediction).
    pub comp_idx: usize,
    /// Number of 8×8 blocks per MCU for this component (h_sampling × v_sampling).
    pub num_blocks: usize,
    pub dc_table: &'a HuffmanTable,
    pub ac_table: &'a HuffmanTable,
}

/// Resolve scan components → Huffman tables and block counts once.
/// Returns an error if any referenced component or table is missing, or if C
/// refuses the DC table.
pub fn resolve_mcu_plan<'a>(
    frame: &FrameHeader,
    scan: &ScanHeader,
    dc_tables: &'a [Option<Arc<HuffmanTable>>; 4],
    ac_tables: &'a [Option<Arc<HuffmanTable>>; 4],
) -> Result<Vec<McuComponentPlan<'a>>> {
    huffman::check_dc_tables(scan, dc_tables, false)?;
    let mut plan = Vec::with_capacity(scan.components.len());

    for scan_comp in &scan.components {
        let (comp_idx, comp) = frame
            .components
            .iter()
            .enumerate()
            .find(|(_, c)| c.id == scan_comp.component_id)
            .ok_or_else(|| {
                JpegError::CorruptData(format!(
                    "scan references unknown component id {}",
                    scan_comp.component_id
                ))
            })?;

        let dc_table = dc_tables[scan_comp.dc_table_index as usize]
            .as_deref()
            .ok_or_else(|| {
                JpegError::CorruptData(format!(
                    "missing DC Huffman table {}",
                    scan_comp.dc_table_index
                ))
            })?;

        let ac_table = ac_tables[scan_comp.ac_table_index as usize]
            .as_deref()
            .ok_or_else(|| {
                JpegError::CorruptData(format!(
                    "missing AC Huffman table {}",
                    scan_comp.ac_table_index
                ))
            })?;

        let num_blocks = (comp.horizontal_sampling as usize) * (comp.vertical_sampling as usize);

        plan.push(McuComponentPlan {
            comp_idx,
            num_blocks,
            dc_table,
            ac_table,
        });
    }

    Ok(plan)
}

/// Decodes MCUs from entropy-coded data. Manages DC prediction per component.
/// `Clone` snapshots the DC predictors for the windowed row-retry loop
/// (P4-58 incremental decode).
#[derive(Clone)]
pub struct McuDecoder {
    dc_pred: [i16; 4],
}

impl McuDecoder {
    pub fn new(num_components: usize) -> Self {
        debug_assert!(num_components <= 4);
        let _ = num_components;
        Self { dc_pred: [0; 4] }
    }

    pub fn dc_prediction(&self, component_index: usize) -> i16 {
        self.dc_pred[component_index]
    }

    /// The predictors of all components, for [`super::mcu_runs`].
    pub(super) fn predictors(&mut self) -> &mut [i16; 4] {
        &mut self.dc_pred
    }

    pub fn reset(&mut self) {
        self.dc_pred = [0; 4];
    }

    #[inline(always)]
    fn predict_dc(&mut self, component_index: usize, dc_diff: i16) -> i16 {
        let dc_pred = &mut self.dc_pred[component_index];
        // jdhuff.c keeps an int predictor and casts the result to JCOEF.
        // Wrapping addition preserves those low 16 bits even on malformed
        // streams whose predictor exceeds the i16 range.
        *dc_pred = dc_pred.wrapping_add(dc_diff);
        *dc_pred
    }

    /// A hit proves all AC coefficients are zero. Return `false` when the
    /// general decoder ran, even if that block also happened to have no AC.
    #[inline(always)]
    pub(super) fn decode_block_with_lookup(
        &mut self,
        reader: &mut BitReader,
        component_index: usize,
        dc_table: &HuffmanTable,
        ac_table: &HuffmanTable,
        coeffs: &mut [i16; 64],
        lookup: Option<&huffman::DcOnlyTable>,
    ) -> Result<bool> {
        if let Some(diff) = lookup.and_then(|table| table.try_decode(reader)) {
            *coeffs = [0; 64];
            coeffs[0] = self.predict_dc(component_index, diff);
            return Ok(true);
        }
        self.decode_block(reader, component_index, dc_table, ac_table, coeffs)?;
        Ok(false)
    }

    /// Decode one 8x8 block of DCT coefficients (in natural/row-major order).
    ///
    /// The reader's cursor is held in locals for the block (`bitstream::HotBits`;
    /// dropping it writes the cursor back to `reader`, on the error paths as
    /// well), so the symbol-to-symbol chain stays in registers.
    ///
    /// Kept out of line on purpose. The Huffman loop's register
    /// allocation depended on everything else inlined into the caller's
    /// loop: through `HotBits` a build without LTO decoded grayscale 22%
    /// slower on x86_64, and on the reader, a change to IDCT code those
    /// decodes never execute (#706) cost a Cortex-A53 4-5% on every
    /// baseline decode. This isolates the general loop (P4-280, P4-282).
    /// The call itself is visible on short blocks on Windows x64 (#793).
    #[inline(never)]
    pub fn decode_block(
        &mut self,
        reader: &mut BitReader,
        component_index: usize,
        dc_table: &HuffmanTable,
        ac_table: &HuffmanTable,
        coeffs: &mut [i16; 64],
    ) -> Result<()> {
        let mut bits: HotBits<'_, '_> = HotBits::new(reader);
        *coeffs = [0i16; 64];

        let dc_diff: i16 = huffman::decode_dc_from(&mut bits, dc_table)?;
        coeffs[0] = self.predict_dc(component_index, dc_diff);

        huffman::decode_ac_from(&mut bits, ac_table, coeffs)?;

        Ok(())
    }

    /// Decode a complete MCU using a pre-resolved plan.
    /// No allocations or lookups happen here — just decode.
    #[inline]
    pub fn decode_mcu_fast(
        &mut self,
        reader: &mut BitReader,
        plan: &[McuComponentPlan],
        blocks: &mut Vec<[i16; 64]>,
    ) -> Result<()> {
        blocks.clear();

        for comp_plan in plan {
            for _ in 0..comp_plan.num_blocks {
                let mut coeffs = [0i16; 64];
                self.decode_block(
                    reader,
                    comp_plan.comp_idx,
                    comp_plan.dc_table,
                    comp_plan.ac_table,
                    &mut coeffs,
                )?;
                blocks.push(coeffs);
            }
        }

        Ok(())
    }

    /// Decode a complete MCU (legacy API, resolves tables per call).
    pub fn decode_mcu(
        &mut self,
        reader: &mut BitReader,
        frame: &FrameHeader,
        scan: &ScanHeader,
        dc_tables: &[Option<Arc<HuffmanTable>>; 4],
        ac_tables: &[Option<Arc<HuffmanTable>>; 4],
        blocks: &mut Vec<[i16; 64]>,
    ) -> Result<()> {
        let plan = resolve_mcu_plan(frame, scan, dc_tables, ac_tables)?;
        self.decode_mcu_fast(reader, &plan, blocks)
    }
}

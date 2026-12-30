//! Colour MCUs through the batched Huffman coder ([`BlockBatch`]).

use super::block_dct::{BlockDct, Plane};
use super::mcu::{McuScan, Restarts};
use super::quant_divisors::quant_divisors;
use super::{BitWriter, DctMethod};
use crate::encode::huffman_batch::{BatchTables, BlockBatch, Plane as Pair};
use crate::simd::aarch64::huffman_batch::StagingQuant;
use core::ops::Range;

/// Codes the MCUs of a colour scan, many blocks at a time.
///
/// Only for the integer transforms: the batch is made for coefficients in the
/// range of 8-bit samples, and theirs are known to stay in it.
pub(super) struct BatchedScan {
    batch: BlockBatch,
    /// Luma's and chroma's quantizer in the form of the kernels that transform
    /// a block and list its coefficients in one go. They have the accurate
    /// transform; without them the scan transforms the blocks first.
    fused: Option<[StagingQuant; 2]>,
    /// DC of the previous block of Y, Cb and Cr.
    prev_dc: [i16; 3],
    restarts: Restarts,
}

impl BatchedScan {
    /// `None` if this coder is not for the scan: the caller has asked for
    /// scalar code, or the coefficients can be too large. `tables` is called
    /// only if it is, since a caller's own tables take 32 KiB.
    pub(super) fn new(
        tables: impl FnOnce() -> BatchTables,
        method: DctMethod,
        [luma, chroma]: [&BlockDct; 2],
        restart_interval: u16,
        is_scalar_requested: bool,
    ) -> Option<Self> {
        if is_scalar_requested {
            return None;
        }
        let fused: Option<[StagingQuant; 2]> = match method {
            DctMethod::IsLow => Some([
                StagingQuant::new(&luma.divisors.divisors)?,
                StagingQuant::new(&chroma.divisors.divisors)?,
            ]),
            DctMethod::IsFast => {
                // A step of 1 keeps the coefficients in range. Steps of 0 and
                // such that wrap can give smaller divisors.
                let least: [u16; 64] = quant_divisors(method, &[1; 64]).divisors;
                let is_small = |dct: &BlockDct| {
                    let divisors = dct.divisors.divisors.iter();
                    divisors.zip(&least).any(|(divisor, least)| divisor < least)
                };
                if is_small(luma) || is_small(chroma) {
                    return None;
                }
                None
            }
            DctMethod::Float => return None,
        };
        Some(Self {
            batch: BlockBatch::new(tables()),
            fused,
            prev_dc: [0; 3],
            restarts: Restarts::new(restart_interval),
        })
    }

    /// Whether [`Self::code`] takes the blocks to `staging` first.
    pub(super) fn needs_staging(&self) -> bool {
        self.fused.is_none()
    }

    /// Transforms and codes the MCUs `mcus` of MCU row `row`, which `planes`
    /// hold, and the restart markers between them. `staging` has room for their
    /// blocks if this scan needs that.
    pub(super) fn code(
        &mut self,
        writer: &mut BitWriter,
        scan: &mut McuScan<'_>,
        planes: &[Plane<'_>; 3],
        row: usize,
        mcus: Range<usize>,
        staging: &mut [[i16; 64]],
    ) {
        let count: usize = mcus.len();
        if self.needs_staging() {
            let blocks: &mut [[i16; 64]] = &mut staging[..count * scan.blocks_per_mcu];
            scan.transform(planes, row, mcus.clone(), blocks);
        }
        for (index, mcu) in mcus.enumerate() {
            if let Some(marker) = self.restarts.advance(1) {
                self.batch.flush(writer);
                self.prev_dc = [0; 3];
                writer.flush_restart();
                writer.write_restart_marker(marker);
            }
            if !self.batch.has_room(scan.blocks_per_mcu) {
                self.batch.flush(writer);
            }
            if self.fused.is_some() {
                self.push_samples(scan, planes, row, mcu);
            } else {
                scan.for_each_block(staging, count, index, |component, block| {
                    let pair: Pair = if component == 0 {
                        Pair::Luma
                    } else {
                        Pair::Chroma
                    };
                    self.batch.push(block, pair, &mut self.prev_dc[component]);
                });
            }
        }
    }

    /// Adds the blocks of an MCU straight from the samples.
    #[inline]
    fn push_samples(
        &mut self,
        scan: &McuScan<'_>,
        planes: &[Plane<'_>; 3],
        row: usize,
        mcu: usize,
    ) {
        let Some([luma, chroma]) = &self.fused else {
            return;
        };
        let (h, v): (usize, usize) = scan.components[0].factors;
        let (real_columns, real_rows): (usize, usize) = scan.components[0].size;
        let y: &Plane<'_> = &planes[0];
        for block_row in 0..v {
            for column in mcu * h..(mcu + 1) * h {
                if row * v + block_row < real_rows && column < real_columns {
                    self.batch.push_samples::<1, 1>(
                        &y.samples[8 * (block_row * y.width + column)..],
                        y.width,
                        luma,
                        Pair::Luma,
                        &mut self.prev_dc[0],
                    );
                } else {
                    self.batch.push_dummy(Pair::Luma);
                }
            }
        }
        let x: usize = 8 * h * mcu;
        // `[1, 2]` in place of the range makes an encode up to 3% slower on an
        // Apple M2.
        #[allow(clippy::needless_range_loop)]
        for component in 1..3 {
            let plane: &Plane<'_> = &planes[component];
            let prev_dc: &mut i16 = &mut self.prev_dc[component];
            let (samples, stride): (&[u8], usize) = (&plane.samples[x..], plane.width);
            let batch: &mut BlockBatch = &mut self.batch;
            match (h, v) {
                (1, 1) => {
                    batch.push_samples::<1, 1>(samples, stride, chroma, Pair::Chroma, prev_dc)
                }
                (2, 1) => {
                    batch.push_samples::<2, 1>(samples, stride, chroma, Pair::Chroma, prev_dc)
                }
                (2, 2) => {
                    batch.push_samples::<2, 2>(samples, stride, chroma, Pair::Chroma, prev_dc)
                }
                _ => {
                    let mut block: [[i16; 64]; 1] = [[0; 64]];
                    let dct: &BlockDct = scan.components[component].dct;
                    dct.row(*plane, (h, v), x, plane.top, &mut block);
                    batch.push(&block[0], Pair::Chroma, prev_dc);
                }
            }
        }
    }

    /// Writes out all blocks that were added.
    pub(super) fn flush(&mut self, writer: &mut BitWriter) {
        self.batch.flush(writer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The files do not show which coder wrote them, so nothing else notices
    /// when a frame takes the wrong one.
    #[test]
    fn integer_transforms_with_coefficients_in_range_are_served() {
        let simd = crate::simd::detect_encoder();
        let batched = |method: DctMethod, step: u16, is_scalar_requested: bool| {
            let fine: BlockDct = BlockDct::new(&simd, method, &[1; 64]);
            let tested: BlockDct = BlockDct::new(&simd, method, &[step; 64]);
            [[&fine, &tested], [&tested, &fine]].map(|dcts| {
                let tables = || BatchTables::Standard;
                BatchedScan::new(tables, method, dcts, 0, is_scalar_requested)
            })
        };
        let is_served = |method: DctMethod, step: u16, is_scalar_requested: bool| {
            batched(method, step, is_scalar_requested).map(|scan| scan.is_some())
        };
        for method in [DctMethod::IsLow, DctMethod::IsFast] {
            assert_eq!(is_served(method, 1, false), [true; 2], "{method:?}");
            assert_eq!(is_served(method, 99, false), [true; 2], "{method:?}");
            assert_eq!(is_served(method, 0, false), [false; 2], "{method:?}");
            assert_eq!(is_served(method, 8192, false), [false; 2], "{method:?}");
            assert_eq!(is_served(method, 1, true), [false; 2], "{method:?}");
        }
        assert_eq!(is_served(DctMethod::Float, 1, false), [false; 2]);
        for (method, needs_staging) in [(DctMethod::IsLow, false), (DctMethod::IsFast, true)] {
            for scan in batched(method, 1, false).into_iter().flatten() {
                assert_eq!(scan.needs_staging(), needs_staging, "{method:?}");
            }
        }
    }
}

//! Colour MCUs through the batched Huffman coder ([`BlockBatch`]).

use super::{gather_downsampled_block, BitWriter, DctMethod, QuantDivisors, Subsampling};
use crate::encode::huffman_batch::{BatchTables, BlockBatch, Plane};
use crate::simd::aarch64::huffman_batch::StagingQuant;

/// The planes of one MCU row, padded to whole MCUs in both directions.
#[derive(Clone, Copy)]
pub(super) struct McuRow<'a> {
    pub(super) y: &'a [u8],
    pub(super) cb: &'a [u8],
    pub(super) cr: &'a [u8],
    pub(super) width: usize,
    pub(super) height: usize,
    /// Rows of luma blocks that lie inside the image. Blocks below them are
    /// dummies (`jccoefct.c`): no AC coefficients, the DC of the block before.
    pub(super) real_block_rows: usize,
}

/// Codes the MCUs of a colour scan, many blocks at a time.
///
/// Only for the islow transform: its coefficients are known to stay in the
/// range that the batch is made for.
pub(super) struct BatchedScan<'a> {
    batch: BlockBatch,
    luma: StagingQuant,
    chroma: StagingQuant,
    chroma_divisors: &'a QuantDivisors,
    fdct_quantize_fn: fn(&mut [i16; 64], &QuantDivisors, &mut [i16; 64]),
    h: usize,
    v: usize,
    /// DC of the previous block of Y, Cb and Cr.
    prev_dc: [i16; 3],
}

impl<'a> BatchedScan<'a> {
    /// Whether a colour scan is one for this coder: its pixels are converted by
    /// rows (`has_color_row`), it uses the islow transform, and the caller has
    /// not asked for scalar code.
    pub(super) fn serves(
        has_color_row: bool,
        method: DctMethod,
        is_scalar_requested: bool,
    ) -> bool {
        has_color_row && method == DctMethod::IsLow && !is_scalar_requested
    }

    /// `None` if a quantization step is too large for the kernels.
    pub(super) fn new(
        tables: BatchTables,
        luma_divisors: &QuantDivisors,
        chroma_divisors: &'a QuantDivisors,
        fdct_quantize_fn: fn(&mut [i16; 64], &QuantDivisors, &mut [i16; 64]),
        subsampling: Subsampling,
    ) -> Option<Self> {
        let (h, v): (u8, u8) = subsampling.sampling_factors();
        Some(Self {
            luma: StagingQuant::new(&luma_divisors.divisors)?,
            chroma: StagingQuant::new(&chroma_divisors.divisors)?,
            batch: BlockBatch::new(tables),
            chroma_divisors,
            fdct_quantize_fn,
            h: h as usize,
            v: v as usize,
            prev_dc: [0; 3],
        })
    }

    /// Transform and quantize the MCU at `x0` and add its blocks in scan
    /// order. `real_block_cols` is the number of luma block columns that lie
    /// inside the image.
    ///
    /// Makes room first, by writing the batch out, if the MCU does not fit.
    #[inline]
    pub(super) fn push_mcu(
        &mut self,
        writer: &mut BitWriter,
        row: &McuRow<'_>,
        x0: usize,
        real_block_cols: usize,
    ) {
        let (h, v): (usize, usize) = (self.h, self.v);
        if !self.batch.has_room(h * v + 2) {
            self.batch.flush(writer);
        }
        let [prev_y, prev_cb, prev_cr] = &mut self.prev_dc;
        for block_row in 0..v {
            for block_col in 0..h {
                if block_row < row.real_block_rows && block_col < real_block_cols {
                    self.batch.push_samples::<1, 1>(
                        &row.y[8 * block_row * row.width + x0 + 8 * block_col..],
                        row.width,
                        &self.luma,
                        Plane::Luma,
                        prev_y,
                    );
                } else {
                    self.batch.push_dummy(Plane::Luma);
                }
            }
        }
        for (plane, prev_dc) in [(row.cb, prev_cb), (row.cr, prev_cr)] {
            let (samples, stride, quant): (&[u8], usize, &StagingQuant) =
                (&plane[x0..], row.width, &self.chroma);
            let batch: &mut BlockBatch = &mut self.batch;
            match (h, v) {
                (1, 1) => {
                    batch.push_samples::<1, 1>(samples, stride, quant, Plane::Chroma, prev_dc)
                }
                (2, 1) => {
                    batch.push_samples::<2, 1>(samples, stride, quant, Plane::Chroma, prev_dc)
                }
                (2, 2) => {
                    batch.push_samples::<2, 2>(samples, stride, quant, Plane::Chroma, prev_dc)
                }
                _ => batch.push(
                    &gather_downsampled_block(
                        plane,
                        row.width,
                        row.height,
                        x0,
                        0,
                        h,
                        v,
                        self.chroma_divisors,
                        self.fdct_quantize_fn,
                    ),
                    Plane::Chroma,
                    prev_dc,
                ),
            }
        }
    }

    /// Write out all blocks that were added.
    pub(super) fn flush(&mut self, writer: &mut BitWriter) {
        self.batch.flush(writer);
    }

    /// Forget the previous DC values, as a restart marker demands.
    pub(super) fn restart(&mut self) {
        self.prev_dc = [0; 3];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The files do not show which coder wrote them, so nothing else notices
    /// when an islow frame takes the wrong one.
    #[test]
    fn only_rows_of_colour_with_the_islow_transform_are_served() {
        for has_color_row in [false, true] {
            for method in [DctMethod::IsLow, DctMethod::IsFast, DctMethod::Float] {
                for is_scalar_requested in [false, true] {
                    let is_served: bool =
                        BatchedScan::serves(has_color_row, method, is_scalar_requested);
                    let expected: bool = matches!(
                        (has_color_row, method, is_scalar_requested),
                        (true, DctMethod::IsLow, false)
                    );
                    assert_eq!(is_served, expected);
                }
            }
        }
    }
}

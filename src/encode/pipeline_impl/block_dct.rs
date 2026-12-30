//! From the samples of a plane to quantized blocks.

use super::quant_divisors::quant_divisors;
use super::{downsample_chroma_block, extract_block, DctMethod, QuantDivisors};
use crate::simd::{BlockRowKernel, BlockRowKernels, EncoderSimdRoutines};

/// Lines of a component's plane, one behind the other without a gap.
#[derive(Clone, Copy)]
pub(super) struct Plane<'a> {
    pub(super) samples: &'a [u8],
    pub(super) width: usize,
    /// Lines in `samples`.
    pub(super) height: usize,
    /// The number of the first of these lines in the whole plane.
    pub(super) top: usize,
}

impl<'a> Plane<'a> {
    /// A whole plane.
    pub(super) fn whole(samples: &'a [u8], width: usize, height: usize) -> Self {
        Self {
            samples,
            width,
            height,
            top: 0,
        }
    }
}

/// Sixteen lines of sixteen samples, the most that a row kernel takes for one
/// block.
type Samples = [[u8; 16]; 16];

/// Fills `block` with the samples for a block at (`x`, `y`) that is not whole,
/// but has at least one sample in `plane`. The edges of the plane repeat as
/// [`BlockDct::row`] says. The number `v` is 1 or 2, as for every row kernel.
// A function of its own, because LLVM 23 (Rust 1.101) unrolls and copies a form
// that it can put into its caller until it takes longer than the transform.
#[inline(never)]
fn with_edges(plane: Plane<'_>, v: usize, x: usize, y: usize, block: &mut Samples) {
    let Plane {
        samples,
        width,
        height,
        ..
    } = plane;
    // Ones for the samples that a line has in the block, the first in the lowest
    // byte, and behind them ones for those that repeat the last one.
    let columns: usize = (width - x).min(16);
    let inside: u128 = u128::MAX.checked_shr(128 - 8 * columns as u32).unwrap_or(0);
    let outside: u128 = !inside;

    let rows: usize = (height - y).min(8 * v);
    let mut rest: &[u8] = &samples[y * width..];
    for row in &mut block[..rows] {
        let (line, others) = rest.split_at(width);
        let last: u128 = u128::from_le_bytes([line[width - 1]; 16]);
        let sixteen: u128 = match rest.get(x..).and_then(<[u8]>::first_chunk) {
            Some(sixteen) => u128::from_le_bytes(*sixteen),
            // The end of the plane.
            None => (rest.iter().skip(x).rev())
                .fold(0, |others: u128, &sample| others << 8 | u128::from(sample)),
        };
        *row = (sixteen & inside | last & outside).to_le_bytes();
        rest = others;
    }
    // The last line completes its group of `v`, and then the last group repeats.
    let complete: usize = (rows + v - 1) & !(v - 1);
    for row in rows..8 * v {
        block[row] = block[if row < complete { row - 1 } else { row - v }];
    }
}

/// A forward transform with the quantizer behind it.
///
/// The transform, its vector kernels and the divisors made for it are chosen
/// together and only here, so that no caller can combine two that do not
/// belong together (#330, #603).
///
/// The divisors come first and are aligned, so that no read of a kernel lies in
/// two cache lines: each of their tables takes a multiple of 128 bytes.
#[repr(C, align(64))]
pub(super) struct BlockDct {
    pub(super) divisors: QuantDivisors,
    /// For one block of samples less 128.
    block: fn(&mut [i16; 64], &QuantDivisors, &mut [i16; 64]),
    rows: BlockRowKernels,
}

impl BlockDct {
    pub(super) fn new(
        simd: &EncoderSimdRoutines,
        method: DctMethod,
        quant_table: &[u16; 64],
    ) -> Self {
        Self {
            divisors: quant_divisors(method, quant_table),
            block: match method {
                DctMethod::IsLow => simd.fdct_quantize,
                DctMethod::IsFast => simd.fdct_ifast_quantize,
                DctMethod::Float => simd.fdct_float_quantize,
            },
            rows: (simd.block_rows)(method),
        }
    }

    /// Fills `output` with the coefficients, in zigzag order, of blocks that
    /// lie side by side in the plane, the first of them at (`x`, `y`).
    ///
    /// A sample of a block is the average of `h` by `v` samples of the plane,
    /// and a block takes `8 * h` by `8 * v` of them. Beyond the right edge the
    /// last column repeats, and below the lines of `plane` the last row of
    /// averages.
    #[inline]
    pub(super) fn row(
        &self,
        plane: Plane<'_>,
        (h, v): (usize, usize),
        x: usize,
        y: usize,
        output: &mut [[i16; 64]],
    ) {
        let y: usize = y - plane.top;
        let kernel = match (h, v) {
            (1, 1) => self.rows.h1v1,
            (2, 1) => self.rows.h2v1,
            (2, 2) => self.rows.h2v2,
            _ => None,
        };
        let mut whole: usize = 0;
        if let Some(kernel) = kernel {
            if y + 8 * v <= plane.height {
                // Divided by 8 * h, where h is 1 or 2. A division instruction
                // would take longer than the rest of this function.
                whole = (plane.width.saturating_sub(x) >> (2 + h)).min(output.len());
            }
            if whole > 0 {
                kernel(
                    &plane.samples[y * plane.width + x..],
                    plane.width,
                    &self.divisors,
                    &mut output[..whole],
                );
            }
        }
        if whole < output.len() {
            let x: usize = x + whole * 8 * h;
            self.one_by_one(kernel, plane, (h, v), x, y, &mut output[whole..]);
        }
    }

    /// The blocks that are not whole, and all of them where there is no kernel
    /// for the ratio; `y` counts from `plane.top`. A function of its own keeps
    /// the callers of [`Self::row`] small.
    #[inline(never)]
    fn one_by_one(
        &self,
        kernel: Option<BlockRowKernel>,
        plane: Plane<'_>,
        (h, v): (usize, usize),
        x: usize,
        y: usize,
        output: &mut [[i16; 64]],
    ) {
        let mut samples: Samples = [[0; 16]; 16];
        for (index, block) in output.chunks_exact_mut(1).enumerate() {
            let x: usize = x + index * 8 * h;
            if let Some(kernel) = kernel {
                with_edges(plane, v, x, y, &mut samples);
                kernel(samples.as_flattened(), 16, &self.divisors, block);
            } else {
                self.single(plane, (h, v), x, y, &mut block[0]);
            }
        }
    }

    /// One block without a row kernel; `y` counts from `plane.top`.
    #[inline(never)]
    fn single(
        &self,
        plane: Plane<'_>,
        (h, v): (usize, usize),
        x: usize,
        y: usize,
        output: &mut [i16; 64],
    ) {
        let Plane {
            samples,
            width,
            height,
            ..
        } = plane;
        let mut block: [i16; 64] = [0; 64];
        if (h, v) == (1, 1) {
            extract_block(samples, width, height, x, y, &mut block);
        } else {
            downsample_chroma_block(samples, width, height, x, y, h, v, &mut block);
        }
        (self.block)(&mut block, &self.divisors, output);
    }
}

//! AArch64 NEON SIMD implementations.
//!
//! NEON is mandatory on ARMv8, so no runtime feature detection is needed.

// libjpeg-turbo-rs: alloc prelude (no_std support, issue #356)
#[allow(unused_imports)]
use alloc::vec::Vec;
#[allow(unused_imports)]
use alloc::{format, vec};
pub mod color;
pub mod color_encode;
// Kept reachable but unreferenced. Making the arch modules crate-private
// (P4-135 criterion 2, #474) turned `dead_code` into a real signal here: some
// NEON items in `downsample` and `quantize` are called by neither the library
// nor any test. The allow is scoped to these two modules so genuine dead code
// elsewhere in the backend still fails the build.
#[allow(dead_code)]
pub mod downsample;
pub mod fdct;
#[cfg(target_endian = "little")]
pub(crate) mod huffman_batch;
pub mod idct;
pub(crate) mod idct_fast;
pub(crate) mod idct_scaled;
#[cfg(target_endian = "little")]
pub(crate) mod magnitudes;
pub mod merged;
#[allow(dead_code)]
pub mod quantize;
pub mod upsample;

use crate::common::types::DctMethod;
use crate::simd::{block_lines, BlockRowKernels, EncoderSimdRoutines, QuantDivisors, SimdRoutines};
use core::arch::aarch64::*;
use fdct::Rows;

/// Return NEON-accelerated decode routines.
pub fn routines() -> SimdRoutines {
    SimdRoutines {
        idct_islow: idct::neon_idct_islow,
        idct_ifast: idct_fast::idct_ifast,
        idct_float: crate::simd::scalar::scalar_idct_float,
        ycbcr_to_rgb_row: color::neon_ycbcr_to_rgb_row,
        fancy_upsample_h2v1: upsample::neon_fancy_upsample_h2v1,
        half_chroma_row: |_| None,
        gray_row: |_| None,
    }
}

/// Return NEON-accelerated encoder routines.
pub fn encoder_routines() -> EncoderSimdRoutines {
    EncoderSimdRoutines {
        rgb_to_ycbcr_row: color_encode::neon_rgb_to_ycbcr_row,
        fdct_quantize: neon_fdct_quantize,
        fdct_float_quantize: crate::simd::scalar::scalar_fdct_float_quantize,
        fdct_ifast_quantize: neon_fdct_ifast_quantize,
        block_rows,
    }
}

/// The kernels for blocks that lie side by side in a plane.
fn block_rows(method: DctMethod) -> BlockRowKernels {
    match method {
        DctMethod::IsLow => BlockRowKernels {
            h1v1: Some(block_row::<1, 1, false>),
            h2v1: Some(block_row::<2, 1, false>),
            h2v2: Some(block_row::<2, 2, false>),
        },
        DctMethod::IsFast => BlockRowKernels {
            h1v1: Some(block_row::<1, 1, true>),
            h2v1: Some(block_row::<2, 1, true>),
            h2v2: Some(block_row::<2, 2, true>),
        },
        DctMethod::Float => BlockRowKernels::default(),
    }
}

/// A [`BlockRowKernel`](crate::simd::BlockRowKernel).
fn block_row<const H: usize, const V: usize, const IS_FAST: bool>(
    samples: &[u8],
    stride: usize,
    quant: &QuantDivisors,
    output: &mut [[i16; 64]],
) {
    for (index, block) in output.iter_mut().enumerate() {
        let samples: &[u8] = &samples[index * 8 * H..];
        // SAFETY: NEON is mandatory on aarch64 (ARMv8).
        unsafe {
            let rows: Rows = load_block::<H, V>(samples, stride);
            transform_and_quantize::<IS_FAST>(rows, quant, block);
        }
    }
}

/// The accurate transform and the quantizer behind `EncoderSimdRoutines`, for
/// a block of samples less 128.
fn neon_fdct_quantize(input: &mut [i16; 64], quant: &QuantDivisors, output: &mut [i16; 64]) {
    // SAFETY: NEON is mandatory on aarch64 (ARMv8).
    unsafe { transform_and_quantize::<false>(load_words(input), quant, output) }
}

/// [`neon_fdct_quantize`] with the fast transform and divisors for it.
fn neon_fdct_ifast_quantize(input: &mut [i16; 64], quant: &QuantDivisors, output: &mut [i16; 64]) {
    // SAFETY: NEON is mandatory on aarch64 (ARMv8).
    unsafe { transform_and_quantize::<true>(load_words(input), quant, output) }
}

#[inline]
#[target_feature(enable = "neon")]
fn load_words(input: &[i16; 64]) -> Rows {
    // SAFETY: `row` is below 8, so the 8 words from `8 * row` on lie inside
    // the array.
    core::array::from_fn(|row| unsafe { vld1q_s16(input.as_ptr().add(8 * row)) })
}

/// The samples, less 128, of the block that begins with the first of
/// `samples`. Each is the average of `H` by `V` samples of the plane, rounded
/// as `jcsample.c` does: up in every second column, down in the others.
#[inline]
#[target_feature(enable = "neon")]
fn load_block<const H: usize, const V: usize>(samples: &[u8], stride: usize) -> Rows {
    #[inline]
    #[target_feature(enable = "neon")]
    fn load(line: &[u8; 16]) -> uint8x16_t {
        // SAFETY: reads the 16 bytes of the array.
        unsafe { vld1q_u8(line.as_ptr()) }
    }
    #[inline]
    #[target_feature(enable = "neon")]
    fn less_middle(row: uint16x8_t) -> int16x8_t {
        vsubq_s16(vreinterpretq_s16_u16(row), vdupq_n_s16(128))
    }
    match (H, V) {
        (1, 1) => block_lines::<8, 8>(samples, stride).map(|line| {
            // SAFETY: reads the 8 bytes of the array.
            less_middle(vmovl_u8(unsafe { vld1_u8(line.as_ptr()) }))
        }),
        (2, 1) => {
            let rounding: uint16x8_t = vreinterpretq_u16_u32(vdupq_n_u32(0x0001_0000));
            block_lines::<16, 8>(samples, stride)
                .map(|line| less_middle(vshrq_n_u16::<1>(vpadalq_u8(rounding, load(line)))))
        }
        (2, 2) => {
            let rounding: uint16x8_t = vreinterpretq_u16_u32(vdupq_n_u32(0x0002_0001));
            let lines: [&[u8; 16]; 16] = block_lines(samples, stride);
            core::array::from_fn(|row| {
                let sums: uint16x8_t = vpadalq_u8(rounding, load(lines[2 * row]));
                let sums: uint16x8_t = vpadalq_u8(sums, load(lines[2 * row + 1]));
                less_middle(vshrq_n_u16::<2>(sums))
            })
        }
        _ => unreachable!("no kernel for this sampling"),
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn transform_and_quantize<const IS_FAST: bool>(
    rows: Rows,
    quant: &QuantDivisors,
    output: &mut [i16; 64],
) {
    let columns: Rows = fdct::transpose(rows);
    let rows: Rows = if IS_FAST {
        fdct::neon_fdct_ifast(columns)
    } else {
        fdct::neon_fdct_islow(columns)
    };
    quantize_zigzag(rows, quant, output);
}

/// Quantizes the coefficients of a block and writes them in zigzag order.
///
/// The quantizer is that of libjpeg-turbo's `jquanti-neon.c`: with the
/// constants of `compute_reciprocal`, `(|c| + correction) * reciprocal`,
/// shifted right by 16 and `shift`, is the division rounded to nearest.
#[inline]
#[target_feature(enable = "neon")]
fn quantize_zigzag(rows: Rows, quant: &QuantDivisors, output: &mut [i16; 64]) {
    let natural: [uint8x16_t; 8] = core::array::from_fn(|row| {
        let at: usize = 8 * row;
        // SAFETY: `row` is below 8, so the 8 words from `at` on lie inside
        // each of the arrays of 64.
        let (reciprocals, corrections, shifts) = unsafe {
            (
                vld1q_u16(quant.reciprocals.as_ptr().add(at)),
                vld1q_u16(quant.corrections.as_ptr().add(at)),
                vld1q_s16(quant.shifts.as_ptr().add(at)),
            )
        };
        let sign: int16x8_t = vshrq_n_s16::<15>(rows[row]);
        let magnitude: uint16x8_t = vreinterpretq_u16_s16(vabsq_s16(rows[row]));
        let corrected: uint16x8_t = vaddq_u16(magnitude, corrections);
        let product: uint16x8_t = vcombine_u16(
            vshrn_n_u32::<16>(vmull_u16(
                vget_low_u16(corrected),
                vget_low_u16(reciprocals),
            )),
            vshrn_n_u32::<16>(vmull_u16(
                vget_high_u16(corrected),
                vget_high_u16(reciprocals),
            )),
        );
        // A shift to the left by a negative number is one to the right.
        let quotient: int16x8_t = vreinterpretq_s16_u16(vshlq_u16(product, vnegq_s16(shifts)));
        vreinterpretq_u8_s16(vsubq_s16(veorq_s16(quotient, sign), sign))
    });

    // Each half of the block is a table of 64 bytes. An index beyond it gives
    // zero, so the two results only need to be put together.
    let [n0, n1, n2, n3, n4, n5, n6, n7] = natural;
    let (upper, lower) = (uint8x16x4_t(n0, n1, n2, n3), uint8x16x4_t(n4, n5, n6, n7));
    for row in 0..8 {
        // SAFETY: `row` is below 8, so the 16 bytes from `16 * row` on lie
        // inside each of the tables of 128, and the 8 words from `8 * row` on
        // inside the output.
        unsafe {
            let from_upper: uint8x16_t = vld1q_u8(ZIGZAG_TBL_LO.as_ptr().add(16 * row));
            let from_lower: uint8x16_t = vld1q_u8(ZIGZAG_TBL_HI.as_ptr().add(16 * row));
            let words: uint8x16_t =
                vorrq_u8(vqtbl4q_u8(upper, from_upper), vqtbl4q_u8(lower, from_lower));
            vst1q_s16(
                output.as_mut_ptr().add(8 * row),
                vreinterpretq_s16_u8(words),
            );
        }
    }
}

/// TBL indices for zigzag reorder: byte offsets into natural[0..31] (64 bytes).
/// Out-of-range 0xFF entries yield 0 from vqtbl4q_u8 (position is in the other half).
#[rustfmt::skip]
static ZIGZAG_TBL_LO: [u8; 128] = [
    0x00, 0x01, 0x02, 0x03, 0x10, 0x11, 0x20, 0x21, 0x12, 0x13, 0x04, 0x05, 0x06, 0x07, 0x14, 0x15,
    0x22, 0x23, 0x30, 0x31, 0xFF, 0xFF, 0x32, 0x33, 0x24, 0x25, 0x16, 0x17, 0x08, 0x09, 0x0A, 0x0B,
    0x18, 0x19, 0x26, 0x27, 0x34, 0x35, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x36, 0x37, 0x28, 0x29, 0x1A, 0x1B, 0x0C, 0x0D, 0x0E, 0x0F, 0x1C, 0x1D, 0x2A, 0x2B, 0x38, 0x39,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x3A, 0x3B, 0x2C, 0x2D, 0x1E, 0x1F, 0x2E, 0x2F, 0x3C, 0x3D, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x3E, 0x3F, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
];

/// TBL indices for zigzag reorder: byte offsets into natural[32..63] (64 bytes).
/// Out-of-range 0xFF entries yield 0 from vqtbl4q_u8 (position is in the other half).
#[rustfmt::skip]
static ZIGZAG_TBL_HI: [u8; 128] = [
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x01, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x02, 0x03, 0x10, 0x11, 0x20, 0x21, 0x12, 0x13, 0x04, 0x05,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
    0x06, 0x07, 0x14, 0x15, 0x22, 0x23, 0x30, 0x31, 0x32, 0x33, 0x24, 0x25, 0x16, 0x17, 0x08, 0x09,
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x0A, 0x0B, 0x18, 0x19, 0x26, 0x27,
    0x34, 0x35, 0x36, 0x37, 0x28, 0x29, 0x1A, 0x1B, 0x0C, 0x0D, 0xFF, 0xFF, 0x0E, 0x0F, 0x1C, 0x1D,
    0x2A, 0x2B, 0x38, 0x39, 0x3A, 0x3B, 0x2C, 0x2D, 0x1E, 0x1F, 0x2E, 0x2F, 0x3C, 0x3D, 0x3E, 0x3F,
];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn neon_rgb_to_ycbcr_matches_scalar() {
        let width: usize = 640;
        let rgb: Vec<u8> = (0..width * 3).map(|i| (i % 256) as u8).collect();

        let mut y_neon: Vec<u8> = vec![0u8; width];
        let mut cb_neon: Vec<u8> = vec![0u8; width];
        let mut cr_neon: Vec<u8> = vec![0u8; width];
        let mut y_scalar: Vec<u8> = vec![0u8; width];
        let mut cb_scalar: Vec<u8> = vec![0u8; width];
        let mut cr_scalar: Vec<u8> = vec![0u8; width];

        color_encode::neon_rgb_to_ycbcr_row(&rgb, &mut y_neon, &mut cb_neon, &mut cr_neon, width);
        crate::encode::color::rgb_to_ycbcr_row(
            &rgb,
            &mut y_scalar,
            &mut cb_scalar,
            &mut cr_scalar,
            width,
        );

        assert_eq!(y_neon, y_scalar, "Y plane mismatch");
        assert_eq!(cb_neon, cb_scalar, "Cb plane mismatch");
        assert_eq!(cr_neon, cr_scalar, "Cr plane mismatch");
    }

    #[test]
    fn neon_rgb_to_ycbcr_matches_scalar_edge_values() {
        for (r, g, b) in [
            (0u8, 0, 0),
            (255, 255, 255),
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
        ] {
            let width: usize = 16;
            let rgb: Vec<u8> = (0..width).flat_map(|_| [r, g, b]).collect();

            let mut y_neon: Vec<u8> = vec![0u8; width];
            let mut cb_neon: Vec<u8> = vec![0u8; width];
            let mut cr_neon: Vec<u8> = vec![0u8; width];
            let mut y_scalar: Vec<u8> = vec![0u8; width];
            let mut cb_scalar: Vec<u8> = vec![0u8; width];
            let mut cr_scalar: Vec<u8> = vec![0u8; width];

            color_encode::neon_rgb_to_ycbcr_row(
                &rgb,
                &mut y_neon,
                &mut cb_neon,
                &mut cr_neon,
                width,
            );
            crate::encode::color::rgb_to_ycbcr_row(
                &rgb,
                &mut y_scalar,
                &mut cb_scalar,
                &mut cr_scalar,
                width,
            );

            assert_eq!(y_neon, y_scalar, "Y mismatch for rgb=({r},{g},{b})");
            assert_eq!(cb_neon, cb_scalar, "Cb mismatch for rgb=({r},{g},{b})");
            assert_eq!(cr_neon, cr_scalar, "Cr mismatch for rgb=({r},{g},{b})");
        }
    }

    /// Regression for the `vld3q_u8` memcpy-lowered overread observed by
    /// `fuzz_encode_diff_c` crash artifact
    /// `crash-41d1713b64753937436c8e5a9c4b65cbf4016245` (2026-05-16):
    /// the compiler may lower the 48-byte LD3 to a memcpy(64) into a stack
    /// temp, and at the tail end of a width-aligned input slice that
    /// memcpy reads up to 16 bytes past the slice end (heap-buffer-overflow
    /// under AddressSanitizer). Test exact width boundaries where this
    /// would trip: 16, 24, 32, 48, 64, 80 pixels (each = exact multiple
    /// of an LD3 chunk size, 16 or 8 pixels at the time). The input slice is
    /// sized to `width * bpp` exactly, with no trailing padding — same shape
    /// as the encode pipeline's per-row slice.
    #[test]
    fn neon_rgb_to_ycbcr_no_tail_overread_at_boundary_widths() {
        for width in [16usize, 24, 32, 48, 64, 80, 96, 112, 128] {
            let rgb: Vec<u8> = (0..width * 3).map(|i| (i % 256) as u8).collect();
            assert_eq!(rgb.len(), width * 3);
            let mut y_neon: Vec<u8> = vec![0u8; width];
            let mut cb_neon: Vec<u8> = vec![0u8; width];
            let mut cr_neon: Vec<u8> = vec![0u8; width];
            let mut y_scalar: Vec<u8> = vec![0u8; width];
            let mut cb_scalar: Vec<u8> = vec![0u8; width];
            let mut cr_scalar: Vec<u8> = vec![0u8; width];

            color_encode::neon_rgb_to_ycbcr_row(
                &rgb,
                &mut y_neon,
                &mut cb_neon,
                &mut cr_neon,
                width,
            );
            crate::encode::color::rgb_to_ycbcr_row(
                &rgb,
                &mut y_scalar,
                &mut cb_scalar,
                &mut cr_scalar,
                width,
            );

            assert_eq!(y_neon, y_scalar, "Y mismatch at width={width}");
            assert_eq!(cb_neon, cb_scalar, "Cb mismatch at width={width}");
            assert_eq!(cr_neon, cr_scalar, "Cr mismatch at width={width}");
        }
    }
}

//! WASM simd128 implementations for JPEG decode and encode operations.
//!
//! Provides 128-bit SIMD kernels for IDCT, color conversion, upsampling,
//! FDCT, quantization, and RGB→YCbCr encoding. The browser's JIT compiler
//! translates simd128 to the host CPU's native SIMD (SSE2/AVX2 on x86_64,
//! NEON on aarch64).

pub mod color;
pub mod color_encode;
pub mod fdct;
pub mod idct;
pub(crate) mod idct_scaled;
pub mod merged;
pub mod upsample;

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

use crate::common::types::DctMethod;
use crate::simd::{block_lines, BlockRowKernels, EncoderSimdRoutines, QuantDivisors, SimdRoutines};

/// Return WASM simd128 decode routines.
pub fn routines() -> SimdRoutines {
    SimdRoutines {
        idct_islow: idct::wasm_idct_islow,
        idct_ifast: crate::simd::scalar::scalar_idct_ifast,
        idct_float: crate::simd::scalar::scalar_idct_float,
        ycbcr_to_rgb_row: color::wasm_ycbcr_to_rgb_row,
        fancy_upsample_h2v1: upsample::wasm_fancy_upsample_h2v1,
        half_chroma_row: |_| None,
        gray_row: |_| None,
    }
}

/// Return WASM simd128 encoder routines.
pub fn encoder_routines() -> EncoderSimdRoutines {
    EncoderSimdRoutines {
        rgb_to_ycbcr_row: color_encode::wasm_rgb_to_ycbcr_row,
        fdct_quantize: wasm_fdct_quantize,
        fdct_float_quantize: crate::simd::scalar::scalar_fdct_float_quantize,
        fdct_ifast_quantize: crate::simd::scalar::scalar_fdct_ifast_quantize,
        block_rows,
    }
}

/// The kernels for blocks that lie side by side in a plane. Only the accurate
/// transform has some.
fn block_rows(method: DctMethod) -> BlockRowKernels {
    match method {
        DctMethod::IsLow => BlockRowKernels {
            h1v1: Some(block_row::<1, 1>),
            h2v1: Some(block_row::<2, 1>),
            h2v2: Some(block_row::<2, 2>),
        },
        DctMethod::IsFast | DctMethod::Float => BlockRowKernels::default(),
    }
}

/// A [`BlockRowKernel`](crate::simd::BlockRowKernel) with the accurate
/// transform.
fn block_row<const H: usize, const V: usize>(
    samples: &[u8],
    stride: usize,
    quant: &QuantDivisors,
    output: &mut [[i16; 64]],
) {
    for (index, coefficients) in output.iter_mut().enumerate() {
        let rows: [v128; 8] = load_block::<H, V>(&samples[index * 8 * H..], stride);
        let mut block: [i16; 64] = [0; 64];
        for (row, words) in rows.into_iter().zip(block.chunks_exact_mut(8)) {
            // SAFETY: writes the 8 words of the chunk; the store has no
            // alignment need.
            unsafe { v128_store(words.as_mut_ptr().cast(), row) };
        }
        wasm_fdct_quantize(&mut block, quant, coefficients);
    }
}

/// The samples, less 128, of the block that begins with the first of
/// `samples`. Each is the average of `H` by `V` samples of the plane, rounded
/// as `jcsample.c` does: up in every second column, down in the others.
#[inline]
fn load_block<const H: usize, const V: usize>(samples: &[u8], stride: usize) -> [v128; 8] {
    /// The sums of neighbours in a line.
    #[inline]
    fn pairs(line: &[u8; 16]) -> v128 {
        // SAFETY: reads the 16 bytes of the array; the load has no alignment
        // need.
        u16x8_extadd_pairwise_u8x16(unsafe { v128_load(line.as_ptr().cast()) })
    }
    let less_middle = |row: v128| i16x8_sub(row, i16x8_splat(128));
    match (H, V) {
        (1, 1) => block_lines::<8, 8>(samples, stride).map(|line| {
            // SAFETY: reads the 8 bytes of the array; the load has no
            // alignment need.
            less_middle(unsafe { u16x8_load_extend_u8x8(line.as_ptr()) })
        }),
        (2, 1) => {
            let rounding: v128 = i16x8(0, 1, 0, 1, 0, 1, 0, 1);
            block_lines::<16, 8>(samples, stride)
                .map(|line| less_middle(u16x8_shr(i16x8_add(pairs(line), rounding), 1)))
        }
        (2, 2) => {
            let rounding: v128 = i16x8(1, 2, 1, 2, 1, 2, 1, 2);
            let lines: [&[u8; 16]; 16] = block_lines(samples, stride);
            core::array::from_fn(|row| {
                let sums: v128 = i16x8_add(pairs(lines[2 * row]), pairs(lines[2 * row + 1]));
                less_middle(u16x8_shr(i16x8_add(sums, rounding), 2))
            })
        }
        _ => unreachable!("no kernel for this sampling"),
    }
}

/// Unsigned multiply-high: (a * b) >> 16 for each u16 lane.
/// Matches `_mm_mulhi_epu16` / `vqdmulhq_u16` behavior.
#[inline(always)]
fn mulhi_u16(a: v128, b: v128) -> v128 {
    let lo: v128 = i32x4_extmul_low_u16x8(a, b);
    let hi: v128 = i32x4_extmul_high_u16x8(a, b);
    let lo_shifted: v128 = u32x4_shr(lo, 16);
    let hi_shifted: v128 = u32x4_shr(hi, 16);
    i8x16_shuffle::<0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29>(
        lo_shifted, hi_shifted,
    )
}

/// Apply sign of `sign_vec` to `val`: positive keeps val, negative negates, zero zeroes.
/// Emulates `_mm256_sign_epi16`.
#[inline(always)]
fn sign_epi16(val: v128, sign_vec: v128) -> v128 {
    let zero: v128 = i16x8_splat(0);
    let neg_val: v128 = i16x8_neg(val);
    let is_neg: v128 = i16x8_lt(sign_vec, zero);
    let is_zero: v128 = i16x8_eq(sign_vec, zero);
    // Where sign < 0: use negated val. Where sign >= 0: use val.
    let selected: v128 = v128_bitselect(neg_val, val, is_neg);
    // Where sign == 0: use zero.
    v128_bitselect(zero, selected, is_zero)
}

/// WASM fused FDCT + SIMD quantize (reciprocal multiply) + zigzag reorder.
///
/// Uses the AVX2 two-mulhi approach to eliminate all division:
///   quantized = sign(coeff) * mulhi(mulhi(abs(coeff) + correction, reciprocal), scale)
#[inline]
fn wasm_fdct_quantize(input: &mut [i16; 64], quant: &QuantDivisors, output: &mut [i16; 64]) {
    let mut dct_output: [i16; 64] = [0i16; 64];
    fdct::wasm_fdct(input, &mut dct_output);

    // SAFETY: simd128 target feature is enabled on the callee via #[target_feature].
    // Input arrays are fixed-size [i16; 64]/[u16; 64], guaranteeing correct length.
    // Output is [i16; 64] with stride=8, satisfying the 64-element write requirement.
    unsafe {
        wasm_quantize_zigzag(&dct_output, quant, output);
    }
}

/// SIMD quantize + zigzag reorder using reciprocal multiply.
#[target_feature(enable = "simd128")]
unsafe fn wasm_quantize_zigzag(coeffs: &[i16; 64], quant: &QuantDivisors, output: &mut [i16; 64]) {
    let zigzag: &[usize; 64] = &crate::common::tables::ZIGZAG_ORDER;

    for i in (0..64).step_by(8) {
        // Gather 8 coefficients in zigzag order
        let mut coeff_buf = [0i16; 8];
        for j in 0..8 {
            coeff_buf[j] = *coeffs.get_unchecked(*zigzag.get_unchecked(i + j));
        }
        let c: v128 = v128_load(coeff_buf.as_ptr() as *const v128);

        // Load zigzag-ordered correction, reciprocal, and scale tables
        let corr: v128 = v128_load(quant.corrections_zigzag.as_ptr().add(i) as *const v128);
        let recip: v128 = v128_load(quant.reciprocals_zigzag.as_ptr().add(i) as *const v128);
        let scale: v128 = v128_load(quant.scales_zigzag.as_ptr().add(i) as *const v128);

        // abs(coeff) + correction
        let abs_c: v128 = i16x8_abs(c);
        let corrected: v128 = i16x8_add(abs_c, corr);

        // step1 = mulhi_u16(corrected, reciprocal) — first reciprocal multiply
        let step1: v128 = mulhi_u16(corrected, recip);

        // step2 = mulhi_u16(step1, scale) — replaces per-element variable shift
        let step2: v128 = mulhi_u16(step1, scale);

        // Restore sign: zero stays zero, sign matched otherwise
        let result: v128 = sign_epi16(step2, c);

        v128_store(output.as_mut_ptr().add(i) as *mut v128, result);
    }
}

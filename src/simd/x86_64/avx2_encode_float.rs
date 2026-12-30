//! AVX2 and FMA: the kernels of [`avx2_encode_blocks`](super::avx2_encode_blocks)
//! for the float transform.
//!
//! The samples are floats from the first transposition to the quantizer. A row
//! then takes two registers, the first with four floats of both blocks, the
//! second with the other four.
//!
//! Each value goes through the sums, products and fused operations of
//! `fdct_float_workspace`, so each rounds as it does there, and the
//! coefficients are those of the scalar kernel to the last bit.

use super::avx2_encode_blocks::{load, quantize_zigzag, rows, transpose, Rows, FLOAT};
use super::ymm;
use crate::encode::fdct::{AAN_C2_MINUS_C6, AAN_C2_PLUS_C6, AAN_C4, AAN_C6};
use crate::simd::{BlockRowKernels, QuantDivisors};
use core::arch::x86_64::*;

/// The CPU has what this file needs.
pub(crate) fn is_supported() -> bool {
    crate::cpu_has!("avx2") && crate::cpu_has!("fma")
}

/// The kernels for blocks that lie side by side in a plane, if the CPU has
/// AVX2 and FMA.
pub(super) fn block_rows() -> BlockRowKernels {
    if !is_supported() {
        return BlockRowKernels::default();
    }
    BlockRowKernels {
        h1v1: Some(block_row::<1, 1>),
        h2v1: Some(block_row::<2, 1>),
        h2v2: Some(block_row::<2, 2>),
    }
}

/// A [`BlockRowKernel`](crate::simd::BlockRowKernel) that needs AVX2 and FMA.
fn block_row<const H: usize, const V: usize>(
    samples: &[u8],
    stride: usize,
    quant: &QuantDivisors,
    output: &mut [[i16; 64]],
) {
    // SAFETY: `block_rows`, the only place that names this function, hands it
    // out only after it has found both features.
    unsafe { block_row_fma::<H, V>(samples, stride, quant, output) }
}

#[target_feature(enable = "avx2,fma")]
fn block_row_fma<const H: usize, const V: usize>(
    samples: &[u8],
    stride: usize,
    quant: &QuantDivisors,
    output: &mut [[i16; 64]],
) {
    let mut nobody: [i16; 64] = [0; 64];
    for (index, pair) in output.chunks_mut(2).enumerate() {
        let samples: &[u8] = &samples[index * 2 * 8 * H..];
        let (rows, first, second): (Rows, _, _) = match pair {
            [first, second] => (load::<H, V, true>(samples, stride), first, second),
            [last] => (load::<H, V, false>(samples, stride), last, &mut nobody),
            _ => unreachable!("chunks of one or two"),
        };
        transform_and_quantize::<H, V>(rows, quant, first, second);
    }
}

/// The transform and quantizer behind `EncoderSimdRoutines`, for a block of
/// samples less 128. Without AVX2 and FMA the scalar kernel runs.
pub(crate) fn avx2_fdct_float_quantize(
    input: &mut [i16; 64],
    quant: &QuantDivisors,
    output: &mut [i16; 64],
) {
    if is_supported() {
        // SAFETY: both features were found just now.
        unsafe { quantize_words(input, quant, output) }
    } else {
        crate::simd::scalar::scalar_fdct_float_quantize(input, quant, output);
    }
}

#[target_feature(enable = "avx2,fma")]
fn quantize_words(input: &[i16; 64], quant: &QuantDivisors, output: &mut [i16; 64]) {
    let rows: Rows = rows!(K => ymm::load_words_twice::<{ 8 * K }, 64>(input));
    transform_and_quantize::<0, 0>(rows, quant, output, &mut [0; 64]);
}

/// Both passes, the quantizer and the zigzag order. `H` and `V` give every
/// kernel a copy of its own, as in `avx2_encode_blocks`.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn transform_and_quantize<const H: usize, const V: usize>(
    rows: Rows,
    quant: &QuantDivisors,
    first: &mut [i16; 64],
    second: &mut [i16; 64],
) {
    let columns: Rows = transpose(rows);
    // Of every column the rows 0 to 3, and the rows 4 to 7.
    let upper: [__m256; 8] = pass(rows!(K => floats(ymm::low_words(columns[K], columns[K]))));
    let lower: [__m256; 8] = pass(rows!(K => floats(ymm::high_words(columns[K], columns[K]))));
    // Of every row the columns 0 to 3, and the columns 4 to 7.
    let left: [__m256; 8] = pass(transpose_fours(
        [upper[0], upper[1], upper[2], upper[3]],
        [lower[0], lower[1], lower[2], lower[3]],
    ));
    let right: [__m256; 8] = pass(transpose_fours(
        [upper[4], upper[5], upper[6], upper[7]],
        [lower[4], lower[5], lower[6], lower[7]],
    ));
    let quantized: Rows = rows!(K => ymm::pack_dwords(
        quantize(left[K], ymm::load_floats_twice::<{ 8 * K }, 64>(&quant.float_divisors)),
        quantize(right[K], ymm::load_floats_twice::<{ 8 * K + 4 }, 64>(&quant.float_divisors)),
    ));
    quantize_zigzag::<H, V, FLOAT>(quantized, quant, first, second);
}

/// The higher word of each pair as a float.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn floats(pairs: __m256i) -> __m256 {
    _mm256_cvtepi32_ps(_mm256_srai_epi32::<16>(pairs))
}

/// Four rows and four more, with four floats of both blocks in each, to
/// columns.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn transpose_fours(upper: [__m256; 4], lower: [__m256; 4]) -> [__m256; 8] {
    macro_rules! columns {
        ($r:ident) => {{
            let (a, b) = (
                _mm256_unpacklo_ps($r[0], $r[1]),
                _mm256_unpackhi_ps($r[0], $r[1]),
            );
            let (c, d) = (
                _mm256_unpacklo_ps($r[2], $r[3]),
                _mm256_unpackhi_ps($r[2], $r[3]),
            );
            (
                _mm256_shuffle_ps::<0b01_00_01_00>(a, c),
                _mm256_shuffle_ps::<0b11_10_11_10>(a, c),
                _mm256_shuffle_ps::<0b01_00_01_00>(b, d),
                _mm256_shuffle_ps::<0b11_10_11_10>(b, d),
            )
        }};
    }
    let (a, b, c, d) = columns!(upper);
    let (e, f, g, h) = columns!(lower);
    [a, b, c, d, e, f, g, h]
}

/// `a * b + c`, rounded once if `f32::mul_add` is there to do so for the scalar
/// kernel.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn multiply_add(a: __m256, b: __m256, c: __m256) -> __m256 {
    if cfg!(feature = "std") {
        _mm256_fmadd_ps(a, b, c)
    } else {
        _mm256_add_ps(_mm256_mul_ps(a, b), c)
    }
}

/// One pass of `jpeg_fdct_float` (`jfdctflt.c`, after Arai, Agui and
/// Nakajima) for the half of the columns that lies in these registers.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn pass(d: [__m256; 8]) -> [__m256; 8] {
    let (t0, t7) = (_mm256_add_ps(d[0], d[7]), _mm256_sub_ps(d[0], d[7]));
    let (t1, t6) = (_mm256_add_ps(d[1], d[6]), _mm256_sub_ps(d[1], d[6]));
    let (t2, t5) = (_mm256_add_ps(d[2], d[5]), _mm256_sub_ps(d[2], d[5]));
    let (t3, t4) = (_mm256_add_ps(d[3], d[4]), _mm256_sub_ps(d[3], d[4]));

    let (even, odd) = (_mm256_add_ps(t0, t3), _mm256_add_ps(t1, t2));
    let (t12, t13) = (_mm256_sub_ps(t1, t2), _mm256_sub_ps(t0, t3));
    let z1: __m256 = _mm256_mul_ps(_mm256_add_ps(t12, t13), _mm256_set1_ps(AAN_C4));

    let (t10, t11, t12) = (
        _mm256_add_ps(t4, t5),
        _mm256_add_ps(t5, t6),
        _mm256_add_ps(t6, t7),
    );
    let z5: __m256 = _mm256_mul_ps(_mm256_sub_ps(t10, t12), _mm256_set1_ps(AAN_C6));
    let z2: __m256 = multiply_add(_mm256_set1_ps(AAN_C2_MINUS_C6), t10, z5);
    let z4: __m256 = multiply_add(_mm256_set1_ps(AAN_C2_PLUS_C6), t12, z5);
    let z3: __m256 = _mm256_mul_ps(t11, _mm256_set1_ps(AAN_C4));
    let (z11, z13) = (_mm256_add_ps(t7, z3), _mm256_sub_ps(t7, z3));

    [
        _mm256_add_ps(even, odd),
        _mm256_add_ps(z11, z4),
        _mm256_add_ps(t13, z1),
        _mm256_sub_ps(z13, z2),
        _mm256_sub_ps(even, odd),
        _mm256_add_ps(z13, z2),
        _mm256_sub_ps(t13, z1),
        _mm256_sub_ps(z11, z4),
    ]
}

/// `quantize_float` of `jcdctmgr.c`: the offset makes the sum positive, so that
/// cutting its fraction off rounds to the nearest number.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn quantize(coefficients: __m256, divisors: __m256) -> __m256i {
    let scaled: __m256 = _mm256_mul_ps(coefficients, divisors);
    let positive: __m256i = _mm256_cvttps_epi32(_mm256_add_ps(scaled, _mm256_set1_ps(16384.5)));
    _mm256_sub_epi32(positive, _mm256_set1_epi32(16384))
}

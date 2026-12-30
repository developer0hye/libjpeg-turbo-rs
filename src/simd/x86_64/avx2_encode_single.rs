//! AVX2: one block of samples to quantized coefficients in zigzag order, for
//! the accurate transform and blocks that have no partner in
//! `avx2_encode_blocks.rs`.
//!
//! A register holds two rows, or two columns, of the block. `a | b` in the
//! comments is a register with `a` in its lower half and `b` in its upper. The
//! passes compute two outputs at a time, as in libjpeg-turbo's
//! `jfdctint-avx2.asm`, and the quantizer takes two rows of the zigzag order at
//! a time, one from each end.

use super::avx2_encode_blocks::{
    add_dwords, average_2x1, average_2x2, quantize, turns, words, zigzag_row, Rows, Turns,
    FIX_0_298631336, FIX_0_390180644, FIX_0_541196100, FIX_0_765366865, FIX_0_899976223,
    FIX_1_175875602, FIX_1_501321110, FIX_1_847759065, FIX_1_961570560, FIX_2_053119869,
    FIX_2_562915447, FIX_3_072711026,
};
use super::ymm;
use crate::simd::{block_lines, QuantDivisors};
use core::arch::x86_64::*;

/// Two rows, or two columns, in each register.
type Halves = [__m256i; 4];

/// The block whose first sample is that of `samples`. A sample of the block is
/// the average of `H` by `V` samples of the plane.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn block<const H: usize, const V: usize>(
    samples: &[u8],
    stride: usize,
    quant: &QuantDivisors,
    output: &mut [i16; 64],
) {
    transform_and_quantize::<H, V>(load::<H, V>(samples, stride), quant, output);
}

/// A block of samples less 128.
#[target_feature(enable = "avx2")]
pub(super) fn block_of_words(input: &[i16; 64], quant: &QuantDivisors, output: &mut [i16; 64]) {
    let rows: Halves = [
        ymm::load_words_apart::<0, 32, 64>(input),
        ymm::load_words_apart::<8, 40, 64>(input),
        ymm::load_words_apart::<16, 48, 64>(input),
        ymm::load_words_apart::<24, 56, 64>(input),
    ];
    transform_and_quantize::<0, 0>(rows, quant, output);
}

/// The rows 0 | 4, 1 | 5, 2 | 6, 3 | 7 of the samples less 128.
#[inline]
#[target_feature(enable = "avx2")]
fn load<const H: usize, const V: usize>(samples: &[u8], stride: usize) -> Halves {
    macro_rules! halves {
        ($k:ident => $row:expr) => {
            [
                halves!(@ $k, 0, $row),
                halves!(@ $k, 1, $row),
                halves!(@ $k, 2, $row),
                halves!(@ $k, 3, $row),
            ]
        };
        (@ $k:ident, $value:literal, $row:expr) => {{
            const $k: usize = $value;
            $row
        }};
    }
    match (H, V) {
        (1, 1) => {
            let lines: [&[u8; 8]; 8] = block_lines(samples, stride);
            halves!(K => _mm256_sub_epi16(
                ymm::load_widened_apart(lines[K], lines[K + 4]),
                _mm256_set1_epi16(128),
            ))
        }
        (2, 1) => {
            let lines: [&[u8; 16]; 8] = block_lines(samples, stride);
            halves!(K => average_2x1(ymm::load_apart(lines[K], lines[K + 4])))
        }
        (2, 2) => {
            let lines: [&[u8; 16]; 16] = block_lines(samples, stride);
            halves!(K => average_2x2(
                ymm::load_apart(lines[2 * K], lines[2 * K + 8]),
                ymm::load_apart(lines[2 * K + 1], lines[2 * K + 9]),
            ))
        }
        _ => unreachable!("no kernel for this sampling"),
    }
}

/// Both passes, the quantizer and the zigzag order.
///
/// `H` and `V` only make a copy of this function for each of its callers, which
/// the compiler then puts into them. One for all takes its registers through
/// memory.
#[inline]
#[target_feature(enable = "avx2")]
fn transform_and_quantize<const H: usize, const V: usize>(
    rows: Halves,
    quant: &QuantDivisors,
    output: &mut [i16; 64],
) {
    let [c04, c31, c26, c75]: Halves = pass::<1>(transpose(rows));
    let columns: Halves = [
        c04,
        ymm::upper_halves(c31, c75),
        c26,
        ymm::lower_halves(c31, c75),
    ];
    let [r04, r31, r26, r75]: Halves = pass::<2>(transpose(columns));
    // Row k | row 7 - k. The rows from 7 on would only make the last four rows
    // of the zigzag order, which the upper halves hold.
    let rows: Rows = [
        ymm::lower_halves(r04, r75),
        ymm::upper_halves(r31, r26),
        ymm::outer_halves(r26, r75),
        ymm::outer_halves(r31, r04),
        ymm::inner_halves(r04, r31),
        ymm::inner_halves(r75, r26),
        ymm::upper_halves(r26, r31),
        _mm256_setzero_si256(),
    ];
    macro_rules! emit {
        ($($z:literal)*) => { $(
            let c: __m256i = zigzag_row::<$z, true>(rows);
            let c: __m256i = quantize::<{ 8 * $z }, { 56 - 8 * $z }>(c, quant);
            ymm::store_word_halves::<{ 8 * $z }, { 56 - 8 * $z }, 64>(c, output);
        )* };
    }
    emit!(0 1 2 3);
}

/// From the rows 0 | 4, 1 | 5, 2 | 6, 3 | 7 to the columns 1 | 0, 3 | 2, 4 | 5,
/// 6 | 7, or from columns to rows.
#[inline]
#[target_feature(enable = "avx2")]
fn transpose([r04, r15, r26, r37]: Halves) -> Halves {
    let (a, b) = (ymm::low_words(r04, r15), ymm::high_words(r04, r15));
    let (c, d) = (ymm::low_words(r26, r37), ymm::high_words(r26, r37));
    [
        ymm::odd_quarters_first(ymm::low_dwords(a, c)),
        ymm::odd_quarters_first(ymm::high_dwords(a, c)),
        ymm::swap_middle_quarters(ymm::low_dwords(b, d)),
        ymm::swap_middle_quarters(ymm::high_dwords(b, d)),
    ]
}

/// One pass of `jpeg_fdct_islow`, from the inputs 1 | 0, 3 | 2, 4 | 5, 6 | 7 to
/// the outputs 0 | 4, 3 | 1, 2 | 6, 7 | 5. The names are those of `jfdctint.c`.
#[inline]
#[target_feature(enable = "avx2")]
fn pass<const PASS: usize>([d10, d32, d45, d67]: Halves) -> Halves {
    // Half of what the shift takes away.
    let half: Turns = [_mm256_set1_epi32(if PASS == 1 { 1 << 10 } else { 1 << 14 }); 2];
    let (tmp1_0, tmp6_7) = (_mm256_add_epi16(d10, d67), _mm256_sub_epi16(d10, d67));
    let (tmp3_2, tmp4_5) = (_mm256_add_epi16(d32, d45), _mm256_sub_epi16(d32, d45));

    let tmp0_1: __m256i = swap(tmp1_0);
    let tmp10_11: __m256i = _mm256_add_epi16(tmp0_1, tmp3_2);
    let tmp13_12: __m256i = _mm256_sub_epi16(tmp0_1, tmp3_2);
    let plus_minus: __m256i = _mm256_set_m128i(_mm_set1_epi16(-1), _mm_set1_epi16(1));
    // tmp10 + tmp11 | tmp10 - tmp11
    let sums: __m256i = _mm256_add_epi16(swap(tmp10_11), _mm256_sign_epi16(tmp10_11, plus_minus));
    let o04: __m256i = if PASS == 1 {
        _mm256_slli_epi16::<2>(sums)
    } else {
        _mm256_srai_epi16::<2>(_mm256_add_epi16(sums, _mm256_set1_epi16(2)))
    };
    let o26: Turns = weigh_halves(
        turns(tmp13_12, swap(tmp13_12)),
        [FIX_0_541196100 + FIX_0_765366865, FIX_0_541196100],
        [FIX_0_541196100 - FIX_1_847759065, FIX_0_541196100],
    );

    let z3_4: __m256i = _mm256_add_epi16(tmp4_5, tmp6_7);
    let z: Turns = weigh_halves(
        turns(z3_4, swap(z3_4)),
        [FIX_1_175875602 - FIX_1_961570560, FIX_1_175875602],
        [FIX_1_175875602 - FIX_0_390180644, FIX_1_175875602],
    );
    let z: Turns = add_dwords(z, half);
    let o75: Turns = weigh_halves(
        turns(tmp4_5, swap(tmp6_7)),
        [FIX_0_298631336 - FIX_0_899976223, -FIX_0_899976223],
        [FIX_2_053119869 - FIX_2_562915447, -FIX_2_562915447],
    );
    let o31: Turns = weigh_halves(
        turns(tmp6_7, swap(tmp4_5)),
        [FIX_3_072711026 - FIX_2_562915447, -FIX_2_562915447],
        [FIX_1_501321110 - FIX_0_899976223, -FIX_0_899976223],
    );
    [
        o04,
        words::<PASS>(add_dwords(o31, z)),
        words::<PASS>(add_dwords(o26, half)),
        words::<PASS>(add_dwords(o75, z)),
    ]
}

/// The halves of `v` the other way round.
#[inline]
#[target_feature(enable = "avx2")]
fn swap(v: __m256i) -> __m256i {
    ymm::inner_halves(v, v)
}

/// `a * x + b * y` for every word of the two registers in `turns`, with factors
/// `[x, y]` for the lower halves and others for the upper.
#[inline]
#[target_feature(enable = "avx2")]
fn weigh_halves(turns: Turns, lower: [i16; 2], upper: [i16; 2]) -> Turns {
    let [lower, upper] = [lower, upper].map(|[x, y]| (i32::from(y)) << 16 | i32::from(x as u16));
    let weights: __m256i = _mm256_set_m128i(_mm_set1_epi32(upper), _mm_set1_epi32(lower));
    [
        _mm256_madd_epi16(turns[0], weights),
        _mm256_madd_epi16(turns[1], weights),
    ]
}

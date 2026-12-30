//! AVX2: blocks of samples to quantized coefficients in zigzag order, two
//! blocks at a time.
//!
//! A register holds the same row, or between the two passes the same column,
//! of two blocks, one in each half. So no step moves anything from one half
//! into the other, and every instruction works for both blocks: the code is
//! that of a kernel for one block in 16-byte registers. A block without a
//! partner takes both halves, or for the accurate transform the kernel in
//! `avx2_encode_single.rs`.
//!
//! The transforms are `jfdctint.c` and `jfdctfst.c`, bit for bit, in the order
//! of steps of libjpeg-turbo's `jfdctint-sse2.asm` and `jfdctfst-sse2.asm`; the
//! quantizer is that of its `jquanti-avx2.asm`. The float transform is in
//! `avx2_encode_float.rs`.

use super::{avx2_encode_single, ymm};
use crate::common::tables::ZIGZAG_ORDER;
use crate::common::types::DctMethod;
use crate::simd::{block_lines, BlockRowKernels, QuantDivisors};
use core::arch::x86_64::*;

/// The transforms, as the constant that tells the kernels apart.
const ACCURATE: u8 = 0;
const FAST: u8 = 1;
pub(super) const FLOAT: u8 = 2;

/// A register for each row, or for each column, of two blocks.
pub(super) type Rows = [__m256i; 8];

/// The kernels for blocks that lie side by side in a plane, if the CPU has
/// what they need.
pub(super) fn block_rows(method: DctMethod) -> BlockRowKernels {
    if !crate::cpu_has!("avx2") {
        return BlockRowKernels::default();
    }
    match method {
        DctMethod::IsLow => BlockRowKernels {
            h1v1: Some(block_row::<1, 1, ACCURATE>),
            h2v1: Some(block_row::<2, 1, ACCURATE>),
            h2v2: Some(block_row::<2, 2, ACCURATE>),
        },
        DctMethod::IsFast => BlockRowKernels {
            h1v1: Some(block_row::<1, 1, FAST>),
            h2v1: Some(block_row::<2, 1, FAST>),
            h2v2: Some(block_row::<2, 2, FAST>),
        },
        DctMethod::Float => super::avx2_encode_float::block_rows(),
    }
}

/// A [`BlockRowKernel`](crate::simd::BlockRowKernel) that needs AVX2.
fn block_row<const H: usize, const V: usize, const METHOD: u8>(
    samples: &[u8],
    stride: usize,
    quant: &QuantDivisors,
    output: &mut [[i16; 64]],
) {
    // SAFETY: `block_rows`, the only place that names this function, hands it
    // out only after it has found AVX2.
    unsafe { block_row_avx2::<H, V, METHOD>(samples, stride, quant, output) }
}

#[target_feature(enable = "avx2")]
fn block_row_avx2<const H: usize, const V: usize, const METHOD: u8>(
    samples: &[u8],
    stride: usize,
    quant: &QuantDivisors,
    output: &mut [[i16; 64]],
) {
    let mut output: &mut [[i16; 64]] = output;
    if METHOD == ACCURATE && output.len() % 2 == 1 {
        let (others, last) = output.split_at_mut(output.len() - 1);
        let samples: &[u8] = &samples[others.len() * 8 * H..];
        avx2_encode_single::block::<H, V>(samples, stride, quant, &mut last[0]);
        output = others;
    }
    let mut nobody: [i16; 64] = [0; 64];
    for (index, pair) in output.chunks_mut(2).enumerate() {
        let samples: &[u8] = &samples[index * 2 * 8 * H..];
        let (rows, first, second): (Rows, _, _) = match pair {
            [first, second] => (load::<H, V, true>(samples, stride), first, second),
            [last] if METHOD != ACCURATE => {
                (load::<H, V, false>(samples, stride), last, &mut nobody)
            }
            _ => unreachable!("chunks of one or two"),
        };
        transform_and_quantize::<H, V, METHOD>(rows, quant, first, second);
    }
}

/// The transform and quantizer behind `EncoderSimdRoutines`, for a block of
/// samples less 128. Without AVX2 the scalar kernel runs.
pub(crate) fn avx2_fdct_quantize(
    input: &mut [i16; 64],
    quant: &QuantDivisors,
    output: &mut [i16; 64],
) {
    if crate::cpu_has!("avx2") {
        // SAFETY: AVX2 was found just now.
        unsafe { avx2_encode_single::block_of_words(input, quant, output) }
    } else {
        crate::simd::scalar::scalar_fdct_quantize(input, quant, output);
    }
}

/// [`avx2_fdct_quantize`] with the fast transform and divisors for it.
pub(crate) fn avx2_fdct_ifast_quantize(
    input: &mut [i16; 64],
    quant: &QuantDivisors,
    output: &mut [i16; 64],
) {
    if crate::cpu_has!("avx2") {
        // SAFETY: AVX2 was found just now.
        unsafe { fast_block_of_words(input, quant, output) }
    } else {
        crate::simd::scalar::scalar_fdct_ifast_quantize(input, quant, output);
    }
}

#[target_feature(enable = "avx2")]
fn fast_block_of_words(input: &[i16; 64], quant: &QuantDivisors, output: &mut [i16; 64]) {
    let rows: Rows = rows!(K => ymm::load_words_twice::<{ 8 * K }, 64>(input));
    transform_and_quantize::<0, 0, FAST>(rows, quant, output, &mut [0; 64]);
}

/// `[f(0), f(1), .. f(7)]` for an expression `f` of the constant `$k`.
///
/// `map` and `from_fn` would take a closure, and the compiler makes a call of
/// some closures with AVX2 code.
macro_rules! rows {
    ($k:ident => $row:expr) => {
        [
            rows!(@ $k, 0, $row),
            rows!(@ $k, 1, $row),
            rows!(@ $k, 2, $row),
            rows!(@ $k, 3, $row),
            rows!(@ $k, 4, $row),
            rows!(@ $k, 5, $row),
            rows!(@ $k, 6, $row),
            rows!(@ $k, 7, $row),
        ]
    };
    (@ $k:ident, $value:literal, $row:expr) => {{
        const $k: usize = $value;
        $row
    }};
}
pub(super) use rows;

/// The samples, less 128, of two blocks side by side, or of one block in both
/// halves (`!IS_PAIR`). Each is the average of `H` by `V` samples of the plane.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load<const H: usize, const V: usize, const IS_PAIR: bool>(
    samples: &[u8],
    stride: usize,
) -> Rows {
    match (H, V, IS_PAIR) {
        (1, 1, true) => {
            let lines: [&[u8; 16]; 8] = block_lines(samples, stride);
            rows!(K => _mm256_sub_epi16(ymm::load_widened(lines[K]), _mm256_set1_epi16(128)))
        }
        (1, 1, false) => {
            let lines: [&[u8; 8]; 8] = block_lines(samples, stride);
            rows!(K => _mm256_sub_epi16(ymm::load_widened_twice(lines[K]), _mm256_set1_epi16(128)))
        }
        (2, 1, true) => {
            let lines: [&[u8; 32]; 8] = block_lines(samples, stride);
            rows!(K => average_2x1(ymm::load(lines[K])))
        }
        (2, 1, false) => {
            let lines: [&[u8; 16]; 8] = block_lines(samples, stride);
            rows!(K => average_2x1(ymm::load_twice::<0, 16>(lines[K])))
        }
        (2, 2, true) => {
            let lines: [&[u8; 32]; 16] = block_lines(samples, stride);
            rows!(K => average_2x2(ymm::load(lines[2 * K]), ymm::load(lines[2 * K + 1])))
        }
        (2, 2, false) => {
            let lines: [&[u8; 16]; 16] = block_lines(samples, stride);
            rows!(K => average_2x2(
                ymm::load_twice::<0, 16>(lines[2 * K]),
                ymm::load_twice::<0, 16>(lines[2 * K + 1]),
            ))
        }
        _ => unreachable!("no kernel for this sampling"),
    }
}

/// The averages, less 128, of the pairs of samples in `line`: rounded down in
/// even columns and up in odd ones, as in `h2v1_downsample` of `jcsample.c`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn average_2x1(line: __m256i) -> __m256i {
    let sums: __m256i = _mm256_maddubs_epi16(line, _mm256_set1_epi8(1));
    let rounding: __m256i = _mm256_set1_epi32((1 - 256) << 16 | (0 - 256) & 0xFFFF);
    _mm256_srai_epi16::<1>(_mm256_add_epi16(sums, rounding))
}

/// The averages, less 128, of two by two samples: one half is rounded down in
/// even columns and up in odd ones, as in `h2v2_downsample` of `jcsample.c`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn average_2x2(upper: __m256i, lower: __m256i) -> __m256i {
    let ones: __m256i = _mm256_set1_epi8(1);
    let sums: __m256i = _mm256_add_epi16(
        _mm256_maddubs_epi16(upper, ones),
        _mm256_maddubs_epi16(lower, ones),
    );
    let rounding: __m256i = _mm256_set1_epi32((2 - 512) << 16 | (1 - 512) & 0xFFFF);
    _mm256_srai_epi16::<2>(_mm256_add_epi16(sums, rounding))
}

/// Rows to columns and back, in both blocks.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn transpose(r: Rows) -> Rows {
    // Pairs of rows, then four, then all eight; the number is the first column.
    let (a0, a4) = (ymm::low_words(r[0], r[1]), ymm::high_words(r[0], r[1]));
    let (b0, b4) = (ymm::low_words(r[2], r[3]), ymm::high_words(r[2], r[3]));
    let (c0, c4) = (ymm::low_words(r[4], r[5]), ymm::high_words(r[4], r[5]));
    let (d0, d4) = (ymm::low_words(r[6], r[7]), ymm::high_words(r[6], r[7]));
    let (ab0, ab2) = (ymm::low_dwords(a0, b0), ymm::high_dwords(a0, b0));
    let (ab4, ab6) = (ymm::low_dwords(a4, b4), ymm::high_dwords(a4, b4));
    let (cd0, cd2) = (ymm::low_dwords(c0, d0), ymm::high_dwords(c0, d0));
    let (cd4, cd6) = (ymm::low_dwords(c4, d4), ymm::high_dwords(c4, d4));
    [
        ymm::low_qwords(ab0, cd0),
        ymm::high_qwords(ab0, cd0),
        ymm::low_qwords(ab2, cd2),
        ymm::high_qwords(ab2, cd2),
        ymm::low_qwords(ab4, cd4),
        ymm::high_qwords(ab4, cd4),
        ymm::low_qwords(ab6, cd6),
        ymm::high_qwords(ab6, cd6),
    ]
}

/// Both passes, the quantizer and the zigzag order.
///
/// `H` and `V` change nothing in here. They give every kernel a copy of its
/// own, of this function and of the quantizer. The compiler makes a function
/// with one caller a part of it; one that all kernels share it calls, with the
/// rows of samples on the stack.
#[inline]
#[target_feature(enable = "avx2")]
fn transform_and_quantize<const H: usize, const V: usize, const METHOD: u8>(
    rows: Rows,
    quant: &QuantDivisors,
    first: &mut [i16; 64],
    second: &mut [i16; 64],
) {
    let columns: Rows = transpose(rows);
    let rows: Rows = if METHOD == FAST {
        fast_pass(transpose(fast_pass(columns)))
    } else {
        accurate_pass::<2>(transpose(accurate_pass::<1>(columns)))
    };
    quantize_zigzag::<H, V, METHOD>(rows, quant, first, second);
}

/// The butterflies both transforms begin with: sums and differences of the
/// inputs 0 and 7, 1 and 6, 2 and 5, 3 and 4.
#[inline]
#[target_feature(enable = "avx2")]
fn butterflies(d: Rows) -> ([__m256i; 4], [__m256i; 4]) {
    (
        [
            _mm256_add_epi16(d[0], d[7]),
            _mm256_add_epi16(d[1], d[6]),
            _mm256_add_epi16(d[2], d[5]),
            _mm256_add_epi16(d[3], d[4]),
        ],
        [
            _mm256_sub_epi16(d[0], d[7]),
            _mm256_sub_epi16(d[1], d[6]),
            _mm256_sub_epi16(d[2], d[5]),
            _mm256_sub_epi16(d[3], d[4]),
        ],
    )
}

/// `v * CONSTANT >> 8` for every word, wrapping as in the scalar kernel.
///
/// 256 times the constant is a word, or a word and 65536. The latter adds
/// `v` to the high half of the product with the word.
#[inline]
#[target_feature(enable = "avx2")]
fn times<const CONSTANT: i32>(v: __m256i) -> __m256i {
    const { assert!(CONSTANT > 0 && CONSTANT < 384) };
    let high: __m256i = _mm256_mulhi_epi16(v, _mm256_set1_epi16((CONSTANT << 8) as i16));
    if CONSTANT < 128 {
        high
    } else {
        _mm256_add_epi16(high, v)
    }
}

/// One pass of `jpeg_fdct_ifast` (`jfdctfst.c`, after Arai, Agui and
/// Nakajima); its two passes are the same.
///
/// libjpeg-turbo's SSE2 code multiplies `v << 2`, which overflows from 8192
/// on. The second pass can reach that in a block of black and white samples.
/// [`times`] has no such limit, so this is the scalar kernel's result always.
#[inline]
#[target_feature(enable = "avx2")]
fn fast_pass(d: Rows) -> Rows {
    let ([s0, s1, s2, s3], [d0, d1, d2, d3]) = butterflies(d);

    let (even, odd) = (_mm256_add_epi16(s0, s3), _mm256_add_epi16(s1, s2));
    let (t12, t13) = (_mm256_sub_epi16(s1, s2), _mm256_sub_epi16(s0, s3));
    let z1: __m256i = times::<181>(_mm256_add_epi16(t12, t13));

    let (t10, t11, t12) = (
        _mm256_add_epi16(d3, d2),
        _mm256_add_epi16(d2, d1),
        _mm256_add_epi16(d1, d0),
    );
    let z5: __m256i = times::<98>(_mm256_sub_epi16(t10, t12));
    let z2: __m256i = _mm256_add_epi16(times::<139>(t10), z5);
    let z4: __m256i = _mm256_add_epi16(times::<334>(t12), z5);
    let z3: __m256i = times::<181>(t11);
    let (z11, z13) = (_mm256_add_epi16(d0, z3), _mm256_sub_epi16(d0, z3));

    [
        _mm256_add_epi16(even, odd),
        _mm256_add_epi16(z11, z4),
        _mm256_add_epi16(t13, z1),
        _mm256_sub_epi16(z13, z2),
        _mm256_sub_epi16(even, odd),
        _mm256_add_epi16(z13, z2),
        _mm256_sub_epi16(t13, z1),
        _mm256_sub_epi16(z11, z4),
    ]
}

// `jfdctint.c`: constants with 13 fractional bits.
pub(super) const FIX_0_298631336: i16 = 2446;
pub(super) const FIX_0_390180644: i16 = 3196;
pub(super) const FIX_0_541196100: i16 = 4433;
pub(super) const FIX_0_765366865: i16 = 6270;
pub(super) const FIX_0_899976223: i16 = 7373;
pub(super) const FIX_1_175875602: i16 = 9633;
pub(super) const FIX_1_501321110: i16 = 12299;
pub(super) const FIX_1_847759065: i16 = 15137;
pub(super) const FIX_1_961570560: i16 = 16069;
pub(super) const FIX_2_053119869: i16 = 16819;
pub(super) const FIX_2_562915447: i16 = 20995;
pub(super) const FIX_3_072711026: i16 = 25172;

/// Words of two registers in turns, as `vpmaddwd` takes them: the lower and
/// the higher four of each half.
pub(super) type Turns = [__m256i; 2];

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn turns(a: __m256i, b: __m256i) -> Turns {
    [ymm::low_words(a, b), ymm::high_words(a, b)]
}

/// `a * x + b * y` for every word of the two registers in `turns`.
#[inline]
#[target_feature(enable = "avx2")]
fn weigh(turns: Turns, x: i16, y: i16) -> Turns {
    let weights: __m256i = _mm256_set1_epi32((y as i32) << 16 | x as u16 as i32);
    [
        _mm256_madd_epi16(turns[0], weights),
        _mm256_madd_epi16(turns[1], weights),
    ]
}

#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn add_dwords(a: Turns, b: Turns) -> Turns {
    [_mm256_add_epi32(a[0], b[0]), _mm256_add_epi32(a[1], b[1])]
}

/// The words that the sums of a pass stand for, without their fraction.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn words<const PASS: usize>([low, high]: Turns) -> __m256i {
    if PASS == 1 {
        ymm::pack_dwords(_mm256_srai_epi32::<11>(low), _mm256_srai_epi32::<11>(high))
    } else {
        ymm::pack_dwords(_mm256_srai_epi32::<15>(low), _mm256_srai_epi32::<15>(high))
    }
}

/// One pass of `jpeg_fdct_islow` (`jfdctint.c`, after Loeffler, Ligtenberg
/// and Moschytz). The first leaves two more fractional bits, the second takes
/// them away again.
#[inline]
#[target_feature(enable = "avx2")]
fn accurate_pass<const PASS: usize>(d: Rows) -> Rows {
    let ([s0, s1, s2, s3], [d0, d1, d2, d3]) = butterflies(d);
    // Half of what the shift takes away, added once for two outputs.
    let half: Turns = [_mm256_set1_epi32(if PASS == 1 { 1 << 10 } else { 1 << 14 }); 2];
    let (t10, t13) = (_mm256_add_epi16(s0, s3), _mm256_sub_epi16(s0, s3));
    let (t11, t12) = (_mm256_add_epi16(s1, s2), _mm256_sub_epi16(s1, s2));
    let (o0, o4) = if PASS == 1 {
        (
            _mm256_slli_epi16::<2>(_mm256_add_epi16(t10, t11)),
            _mm256_slli_epi16::<2>(_mm256_sub_epi16(t10, t11)),
        )
    } else {
        let t10: __m256i = _mm256_add_epi16(t10, _mm256_set1_epi16(2));
        (
            _mm256_srai_epi16::<2>(_mm256_add_epi16(t10, t11)),
            _mm256_srai_epi16::<2>(_mm256_sub_epi16(t10, t11)),
        )
    };
    let t: Turns = turns(t13, t12);
    let o2: Turns = weigh(t, FIX_0_541196100 + FIX_0_765366865, FIX_0_541196100);
    let o6: Turns = weigh(t, FIX_0_541196100, FIX_0_541196100 - FIX_1_847759065);

    // In C's words d3, d2, d1, d0 are tmp4, tmp5, tmp6, tmp7.
    let z: Turns = turns(_mm256_add_epi16(d3, d1), _mm256_add_epi16(d2, d0));
    let z3: Turns = weigh(z, FIX_1_175875602 - FIX_1_961570560, FIX_1_175875602);
    let z4: Turns = weigh(z, FIX_1_175875602, FIX_1_175875602 - FIX_0_390180644);
    let (z3, z4) = (add_dwords(z3, half), add_dwords(z4, half));
    let outer: Turns = turns(d3, d0);
    let o7: Turns = weigh(outer, FIX_0_298631336 - FIX_0_899976223, -FIX_0_899976223);
    let o1: Turns = weigh(outer, -FIX_0_899976223, FIX_1_501321110 - FIX_0_899976223);
    let inner: Turns = turns(d2, d1);
    let o5: Turns = weigh(inner, FIX_2_053119869 - FIX_2_562915447, -FIX_2_562915447);
    let o3: Turns = weigh(inner, -FIX_2_562915447, FIX_3_072711026 - FIX_2_562915447);

    [
        o0,
        words::<PASS>(add_dwords(o1, z4)),
        words::<PASS>(add_dwords(o2, half)),
        words::<PASS>(add_dwords(o3, z3)),
        o4,
        words::<PASS>(add_dwords(o5, z4)),
        words::<PASS>(add_dwords(o6, half)),
        words::<PASS>(add_dwords(o7, z3)),
    ]
}

/// No row in this place of a [`Pick`].
const NONE: usize = 8;

/// The shuffles that put coefficients of the zigzag row `Z` into place. They
/// come from a register whose pair of columns `k` is that of row `ROWS[k]`.
struct Pick<const Z: usize, const R0: usize, const R1: usize, const R2: usize, const R3: usize>;
impl<const Z: usize, const R0: usize, const R1: usize, const R2: usize, const R3: usize>
    Pick<Z, R0, R1, R2, R3>
{
    /// For two blocks.
    const TWICE: ymm::Table = Self::table(false);
    /// For the rows `Z` and `7 - Z` of one block.
    const BOTH_ENDS: ymm::Table = Self::table(true);

    const fn table(is_both_ends: bool) -> ymm::Table {
        // A byte with the top bit set makes a zero.
        let mut table: [u8; 32] = [0x80; 32];
        let mut byte: usize = 0;
        while byte < 32 {
            let is_mirrored: bool = is_both_ends && byte >= 16;
            let z: usize = if is_mirrored { 7 - Z } else { Z };
            let natural: usize = ZIGZAG_ORDER[8 * z + byte % 16 / 2];
            let (row, column) = (natural / 8, natural % 8);
            let is_here: bool = if is_mirrored {
                [R3, R2, R1, R0][column / 2] == 7 - row
            } else {
                [R0, R1, R2, R3][column / 2] == row
            };
            if is_here {
                table[byte] = (2 * column + byte % 2) as u8;
            }
            byte += 1;
        }
        ymm::Table(table)
    }
}

/// The eight coefficients of the zigzag row `Z` of two blocks, from their rows.
///
/// With `IS_BOTH_ENDS` those of the rows `Z` and `7 - Z` of one block, `Z` less
/// than 4. The upper half of `r[k]` is then row `7 - k`: the second half of the
/// order is the first one read from behind, with 63 less the index.
///
/// Of the coefficients that a row of the order brings together, up to four are
/// neighbours in their block, and those of several rows lie in different
/// columns: blended, they need one byte shuffle together.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn zigzag_row<const Z: usize, const IS_BOTH_ENDS: bool>(r: Rows) -> __m256i {
    /// The rows whose numbers stand in the brackets, by pairs of columns.
    macro_rules! blended {
        ($a:expr, $mask:literal, $b:literal) => {
            if IS_BOTH_ENDS {
                _mm256_blend_epi32::<{ $mask | ($mask as u8).reverse_bits() as i32 }>($a, r[$b])
            } else {
                _mm256_blend_epi32::<{ $mask * 0x11 }>($a, r[$b])
            }
        };
    }
    macro_rules! pick {
        ($from:expr, $r0:expr, $r1:expr, $r2:expr, $r3:expr) => {
            ymm::shuffle_bytes(
                $from,
                if IS_BOTH_ENDS {
                    &Pick::<Z, { $r0 }, { $r1 }, { $r2 }, { $r3 }>::BOTH_ENDS
                } else {
                    &Pick::<Z, { $r0 }, { $r1 }, { $r2 }, { $r3 }>::TWICE
                },
            )
        };
    }
    let [a, b, c]: [__m256i; 3] = match Z {
        0 => [
            pick!(r[0], 0, 0, NONE, NONE),
            pick!(r[1], 1, 1, NONE, NONE),
            pick!(r[2], 2, NONE, NONE, NONE),
        ],
        1 => [
            pick!(blended!(blended!(r[3], 2, 1), 4, 0), 3, 1, 0, NONE),
            pick!(r[2], 2, 2, NONE, NONE),
            pick!(r[4], 4, NONE, NONE, NONE),
        ],
        2 => [
            pick!(blended!(blended!(r[5], 2, 2), 4, 1), 5, 2, 1, NONE),
            pick!(r[4], 4, 4, NONE, NONE),
            pick!(blended!(r[6], 2, 3), 6, 3, NONE, NONE),
        ],
        3 => [
            pick!(blended!(r[3], 8, 0), NONE, 3, 3, 0),
            pick!(r[1], NONE, NONE, 1, 1),
            pick!(r[2], NONE, NONE, 2, NONE),
        ],
        4 => [
            pick!(blended!(r[4], 1, 7), 7, 4, 4, NONE),
            pick!(r[6], 6, 6, NONE, NONE),
            pick!(r[5], NONE, 5, NONE, NONE),
        ],
        5 => [
            pick!(blended!(blended!(r[2], 4, 5), 2, 6), NONE, 6, 5, 2),
            pick!(r[3], NONE, NONE, 3, 3),
            pick!(blended!(r[1], 4, 4), NONE, NONE, 4, 1),
        ],
        6 => [
            pick!(blended!(blended!(r[4], 4, 6), 2, 7), NONE, 7, 6, 4),
            pick!(r[5], NONE, NONE, 5, 5),
            pick!(r[3], NONE, NONE, NONE, 3),
        ],
        7 => [
            pick!(r[7], NONE, NONE, 7, 7),
            pick!(r[6], NONE, NONE, 6, 6),
            pick!(r[5], NONE, NONE, NONE, 5),
        ],
        _ => unreachable!("the order has eight rows of eight"),
    };
    _mm256_or_si256(_mm256_or_si256(a, b), c)
}

/// The quotients of twice eight coefficients in zigzag order, those from
/// `LOWER` on in the lower half and those from `UPPER` on in the upper, rounded
/// to the nearest number.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn quantize<const LOWER: usize, const UPPER: usize>(
    coefficients: __m256i,
    quant: &QuantDivisors,
) -> __m256i {
    macro_rules! steps {
        ($table:expr) => {
            if LOWER == UPPER {
                ymm::load_steps_twice::<LOWER, 64>(&$table)
            } else {
                ymm::load_steps_apart::<LOWER, UPPER, 64>(&$table)
            }
        };
    }
    let corrected: __m256i = _mm256_add_epi16(
        _mm256_abs_epi16(coefficients),
        steps!(quant.corrections_zigzag),
    );
    let product: __m256i = _mm256_mulhi_epu16(corrected, steps!(quant.reciprocals_zigzag));
    let quotient: __m256i = _mm256_mulhi_epu16(product, steps!(quant.scales_zigzag));
    _mm256_sign_epi16(quotient, coefficients)
}

/// Quantizes the coefficients of two blocks and writes them in zigzag order.
/// Those of the float transform come quantized.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn quantize_zigzag<const H: usize, const V: usize, const METHOD: u8>(
    rows: Rows,
    quant: &QuantDivisors,
    first: &mut [i16; 64],
    second: &mut [i16; 64],
) {
    macro_rules! emit {
        ($($z:literal)*) => { $(
            let mut c: __m256i = zigzag_row::<$z, false>(rows);
            if METHOD != FLOAT {
                c = quantize::<{ 8 * $z }, { 8 * $z }>(c, quant);
            }
            ymm::store_words_apart::<{ 8 * $z }, 64>(c, first, second);
        )* };
    }
    emit!(0 1 2 3 4 5 6 7);
}

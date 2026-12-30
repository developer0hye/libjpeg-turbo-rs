//! The fast inverse DCT (`DctMethod::IsFast`) in 16 bits, eight columns or rows
//! at a time.
//!
//! The arithmetic is that of libjpeg-turbo's `jidctfst-sse2.asm`. Where the
//! values of a block do not fit into 16 bits, the same sums wrap, so the samples
//! are the same for every input. New is the shorter way for blocks whose
//! coefficients lie in the first four rows and columns.
//!
//! The kernel exists twice: with the instructions of SSE2, and for processors
//! with AVX2, which need no copies of registers and multiply two rows at a time.

use core::arch::x86_64::*;

use super::avx2_idct_sums::BlockRows;
use super::ymm::{self, averages, high_products, pack_eight_words};
use crate::decode::idct::AANSCALES;

/// The fractional bits of the constants, and those that `pmulhw` leaves for the
/// other factor.
const CONST_BITS: i32 = 8;
const PRE_SHIFT: i32 = 2;
const fn constant(times_256: i16) -> i16 {
    times_256 << (16 - CONST_BITS - PRE_SHIFT)
}
const F_1_082: i16 = constant(277);
const F_1_414: i16 = constant(362);
const F_1_847: i16 = constant(473);
/// 2.613 is more than 16 bits allow. The rest of 1 is subtracted.
const F_MINUS_1_613: i16 = constant(256 - 669);

/// The first pass leaves two fractional bits, and the whole transform a factor
/// of 8.
const FINAL_SHIFT: i32 = 5;

/// `x` times a constant, rounded down. `x` must have less than 14 bits, or it
/// wraps as in C.
macro_rules! times {
    ($x:expr, $constant:expr) => {
        _mm_mulhi_epi16(_mm_slli_epi16::<PRE_SHIFT>($x), _mm_set1_epi16($constant))
    };
}

/// What the even and the odd half of a pass give, put together.
macro_rules! both_halves {
    ([$e0:expr, $e1:expr, $e2:expr, $e3:expr], [$o4:expr, $o5:expr, $o6:expr, $o7:expr]) => {
        [
            _mm_add_epi16($e0, $o7),
            _mm_add_epi16($e1, $o6),
            _mm_add_epi16($e2, $o5),
            _mm_sub_epi16($e3, $o4),
            _mm_add_epi16($e3, $o4),
            _mm_sub_epi16($e2, $o5),
            _mm_sub_epi16($e1, $o6),
            _mm_sub_epi16($e0, $o7),
        ]
    };
}

/// One pass (figure 4-8 in Pennebaker and Mitchell's book, as `jidctfst.c`
/// names the values).
macro_rules! pass {
    ($rows:expr) => {{
        let [s0, s1, s2, s3, s4, s5, s6, s7]: [__m128i; 8] = $rows;
        let tmp10: __m128i = _mm_add_epi16(s0, s4);
        let tmp11: __m128i = _mm_sub_epi16(s0, s4);
        let tmp13: __m128i = _mm_add_epi16(s2, s6);
        let tmp12: __m128i = _mm_sub_epi16(times!(_mm_sub_epi16(s2, s6), F_1_414), tmp13);
        let even: [__m128i; 4] = [
            _mm_add_epi16(tmp10, tmp13),
            _mm_add_epi16(tmp11, tmp12),
            _mm_sub_epi16(tmp11, tmp12),
            _mm_sub_epi16(tmp10, tmp13),
        ];
        let z13: __m128i = _mm_add_epi16(s5, s3);
        let z10: __m128i = _mm_sub_epi16(s5, s3);
        let z11: __m128i = _mm_add_epi16(s1, s7);
        let z12: __m128i = _mm_sub_epi16(s1, s7);
        let o7: __m128i = _mm_add_epi16(z11, z13);
        let tmp11: __m128i = times!(_mm_sub_epi16(z11, z13), F_1_414);
        let z5: __m128i = times!(_mm_add_epi16(z10, z12), F_1_847);
        let tmp10: __m128i = _mm_sub_epi16(times!(z12, F_1_082), z5);
        let tmp12: __m128i = _mm_sub_epi16(times!(z10, F_MINUS_1_613), z10);
        let o6: __m128i = _mm_sub_epi16(_mm_add_epi16(tmp12, z5), o7);
        let o5: __m128i = _mm_sub_epi16(tmp11, o6);
        let o4: __m128i = _mm_add_epi16(tmp10, o5);
        let [e0, e1, e2, e3] = even;
        both_halves!([e0, e1, e2, e3], [o4, o5, o6, o7])
    }};
}

/// [`pass!`] without its last four inputs, which are 0.
macro_rules! pass_of_four {
    ($rows:expr) => {{
        let [s0, s1, s2, s3]: [__m128i; 4] = $rows;
        let tmp12: __m128i = _mm_sub_epi16(times!(s2, F_1_414), s2);
        let even: [__m128i; 4] = [
            _mm_add_epi16(s0, s2),
            _mm_add_epi16(s0, tmp12),
            _mm_sub_epi16(s0, tmp12),
            _mm_sub_epi16(s0, s2),
        ];
        let z10: __m128i = _mm_sub_epi16(_mm_setzero_si128(), s3);
        let o7: __m128i = _mm_add_epi16(s1, s3);
        // `z11 - z13` and `z10 + z12` are the same here.
        let difference: __m128i = _mm_sub_epi16(s1, s3);
        let tmp11: __m128i = times!(difference, F_1_414);
        let z5: __m128i = times!(difference, F_1_847);
        let tmp10: __m128i = _mm_sub_epi16(times!(s1, F_1_082), z5);
        let tmp12: __m128i = _mm_add_epi16(times!(z10, F_MINUS_1_613), s3);
        let o6: __m128i = _mm_sub_epi16(_mm_add_epi16(tmp12, z5), o7);
        let o5: __m128i = _mm_sub_epi16(tmp11, o6);
        let o4: __m128i = _mm_add_epi16(tmp10, o5);
        let [e0, e1, e2, e3] = even;
        both_halves!([e0, e1, e2, e3], [o4, o5, o6, o7])
    }};
}

/// Columns become rows.
macro_rules! transpose {
    ($rows:expr) => {{
        let [r0, r1, r2, r3, r4, r5, r6, r7]: [__m128i; 8] = $rows;
        let (a0, a4) = (_mm_unpacklo_epi16(r0, r1), _mm_unpackhi_epi16(r0, r1));
        let (a1, a5) = (_mm_unpacklo_epi16(r2, r3), _mm_unpackhi_epi16(r2, r3));
        let (a2, a6) = (_mm_unpacklo_epi16(r4, r5), _mm_unpackhi_epi16(r4, r5));
        let (a3, a7) = (_mm_unpacklo_epi16(r6, r7), _mm_unpackhi_epi16(r6, r7));
        let (b0, b1) = (_mm_unpacklo_epi32(a0, a1), _mm_unpackhi_epi32(a0, a1));
        let (b2, b3) = (_mm_unpacklo_epi32(a2, a3), _mm_unpackhi_epi32(a2, a3));
        let (b4, b5) = (_mm_unpacklo_epi32(a4, a5), _mm_unpackhi_epi32(a4, a5));
        let (b6, b7) = (_mm_unpacklo_epi32(a6, a7), _mm_unpackhi_epi32(a6, a7));
        [
            _mm_unpacklo_epi64(b0, b2),
            _mm_unpackhi_epi64(b0, b2),
            _mm_unpacklo_epi64(b1, b3),
            _mm_unpackhi_epi64(b1, b3),
            _mm_unpacklo_epi64(b4, b6),
            _mm_unpackhi_epi64(b4, b6),
            _mm_unpacklo_epi64(b5, b7),
            _mm_unpackhi_epi64(b5, b7),
        ]
    }};
}

/// [`transpose!`] for rows whose last four words are 0, without the last four
/// rows of its result.
macro_rules! transpose_four {
    ($rows:expr) => {{
        let [r0, r1, r2, r3, r4, r5, r6, r7]: [__m128i; 8] = $rows;
        let (a0, a1) = (_mm_unpacklo_epi16(r0, r1), _mm_unpacklo_epi16(r2, r3));
        let (a2, a3) = (_mm_unpacklo_epi16(r4, r5), _mm_unpacklo_epi16(r6, r7));
        let (b0, b1) = (_mm_unpacklo_epi32(a0, a1), _mm_unpackhi_epi32(a0, a1));
        let (b2, b3) = (_mm_unpacklo_epi32(a2, a3), _mm_unpackhi_epi32(a2, a3));
        [
            _mm_unpacklo_epi64(b0, b2),
            _mm_unpackhi_epi64(b0, b2),
            _mm_unpacklo_epi64(b1, b3),
            _mm_unpackhi_epi64(b1, b3),
        ]
    }};
}

/// The samples of the columns, two rows of them in each register.
macro_rules! samples {
    ($columns:expr, $pack:ident) => {{
        let [c0, c1, c2, c3, c4, c5, c6, c7]: [__m128i; 8] = $columns;
        macro_rules! packed {
            ($a:expr, $b:expr) => {
                $pack(
                    _mm_srai_epi16::<FINAL_SHIFT>($a),
                    _mm_srai_epi16::<FINAL_SHIFT>($b),
                )
            };
        }
        let level: __m128i = _mm_set1_epi8(-128);
        let a: __m128i = _mm_xor_si128(packed!(c0, c4), level);
        let b: __m128i = _mm_xor_si128(packed!(c1, c5), level);
        let c: __m128i = _mm_xor_si128(packed!(c2, c6), level);
        let d: __m128i = _mm_xor_si128(packed!(c3, c7), level);
        // Columns 0 and 1 in the lower half, 4 and 5 in the upper one.
        let (ab, ef) = (_mm_unpacklo_epi8(a, b), _mm_unpackhi_epi8(a, b));
        let (cd, gh) = (_mm_unpacklo_epi8(c, d), _mm_unpackhi_epi8(c, d));
        let (l0, l1) = (_mm_unpacklo_epi16(ab, cd), _mm_unpackhi_epi16(ab, cd));
        let (h0, h1) = (_mm_unpacklo_epi16(ef, gh), _mm_unpackhi_epi16(ef, gh));
        [
            _mm_unpacklo_epi32(l0, h0),
            _mm_unpackhi_epi32(l0, h0),
            _mm_unpacklo_epi32(l1, h1),
            _mm_unpackhi_epi32(l1, h1),
        ]
    }};
}

/// Stores two rows of samples from each register.
macro_rules! store {
    ($pairs_of_rows:expr, $to:expr) => {
        for (index, rows) in $pairs_of_rows.into_iter().enumerate() {
            $to.store(rows, [2 * index, 2 * index + 1]);
        }
    };
}

/// Safe form for one block of 64 samples (`SimdRoutines::idct_ifast`).
pub(crate) fn idct_ifast(coeffs: &[i16; 64], quant: &[u16; 64], output: &mut [u8; 64]) {
    // SAFETY: eight rows of 8 bytes, one after the other, are the whole array.
    unsafe { idct_ifast_strided(coeffs, quant, output.as_mut_ptr(), 8) };
}

/// Transforms a block, both arrays in natural order, and stores its samples.
///
/// # Safety
///
/// `output` must be valid for writes of 8 bytes at every multiple of `stride`
/// from 0 to `7 * stride`.
#[inline(never)]
pub(crate) unsafe fn idct_ifast_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    output: *mut u8,
    stride: usize,
) {
    // SAFETY: the caller vouches for `output`. AVX2 is checked here, and every
    // x86-64 processor has SSE2.
    unsafe {
        let to: BlockRows = BlockRows::new(output, stride);
        if crate::cpu_has!("avx2") {
            transform_avx2(coeffs, quant, to);
        } else {
            transform_sse2(coeffs, quant, to);
        }
    }
}

/// [`idct_ifast_strided`] as on a processor without AVX2.
///
/// # Safety
///
/// As for [`idct_ifast_strided`].
#[cfg(test)]
pub(crate) unsafe fn sse2_idct_ifast_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    output: *mut u8,
    stride: usize,
) {
    // SAFETY: the caller vouches for `output`, and every x86-64 processor has
    // SSE2.
    unsafe { transform_sse2(coeffs, quant, BlockRows::new(output, stride)) }
}

/// What the transform leaves out, times 2^14 (`aanscales` in `jddctmgr.c`).
static SCALES: [u16; 64] = {
    let mut scales: [u16; 64] = [0; 64];
    let mut i: usize = 0;
    while i < 64 {
        scales[i] = AANSCALES[i] as u16;
        i += 1;
    }
    scales
};

/// `(step * scale + 2^11) >> 12` as words, as in `jddctmgr.c`. The average with 0
/// divides by 2 and rounds up.
macro_rules! multipliers {
    ($steps:expr, $scales:expr, $zero:expr,
     $mullo:ident, $mulhi:ident, $sll:ident, $srl:ident, $avg:ident, $add:ident) => {{
        let (steps, scales) = ($steps, $scales);
        let (low, high) = ($mullo(steps, scales), $mulhi(steps, scales));
        $add($sll::<4>(high), $avg($srl::<11>(low), $zero))
    }};
}

/// Transforms the dequantized rows of a block and stores the samples.
macro_rules! transform {
    ($rows:expr, $to:expr, $pack:ident) => {
        store!(samples!(pass!(transpose!(pass!($rows))), $pack), $to)
    };
}

/// [`transform!`] for the first four rows of a block whose other coefficients
/// are 0, as are those in the columns 4 to 7.
macro_rules! transform_corner {
    ($rows:expr, $to:expr, $pack:ident) => {
        store!(
            samples!(pass_of_four!(transpose_four!(pass_of_four!($rows))), $pack),
            $to
        )
    };
}

/// All samples of a block whose only coefficient is the first word of `row`.
macro_rules! uniform {
    ($row:expr, $to:expr) => {{
        let words: __m128i = _mm_shufflelo_epi16::<0>($row);
        let words: __m128i = _mm_srai_epi16::<FINAL_SHIFT>(_mm_unpacklo_epi64(words, words));
        let samples: __m128i = _mm_xor_si128(_mm_packs_epi16(words, words), _mm_set1_epi8(-128));
        store!([samples; 4], $to)
    }};
}

#[target_feature(enable = "avx2")]
fn transform_avx2(coeffs: &[i16; 64], quant: &[u16; 64], to: BlockRows) {
    let c01: __m256i = ymm::load_words::<0, 64>(coeffs);
    let c23: __m256i = ymm::load_words::<16, 64>(coeffs);
    let c45: __m256i = ymm::load_words::<32, 64>(coeffs);
    let c67: __m256i = ymm::load_words::<48, 64>(coeffs);
    macro_rules! two_rows {
        ($coeffs:expr, $at:literal) => {{
            let multipliers: __m256i = multipliers!(
                ymm::load_steps::<$at, 64>(quant),
                ymm::load_steps::<$at, 64>(&SCALES),
                _mm256_setzero_si256(),
                _mm256_mullo_epi16,
                high_products,
                _mm256_slli_epi16,
                _mm256_srli_epi16,
                averages,
                _mm256_add_epi16
            );
            let rows: __m256i = _mm256_mullo_epi16($coeffs, multipliers);
            (
                _mm256_castsi256_si128(rows),
                _mm256_extracti128_si256::<1>(rows),
            )
        }};
    }
    let ((r0, r1), (r2, r3)) = (two_rows!(c01, 0), two_rows!(c23, 16));
    let bottom: __m256i = _mm256_or_si256(c45, c67);
    if _mm256_testz_si256(bottom, bottom) != 0 {
        let row_1: __m256i = _mm256_blend_epi32::<0x0F>(c01, _mm256_setzero_si256());
        let top: __m256i = _mm256_or_si256(c01, c23);
        if _mm256_testz_si256(top, _mm256_setr_epi64x(0, -1, 0, -1)) != 0 {
            let but_the_dc: __m256i = _mm256_or_si256(
                _mm256_or_si256(c23, row_1),
                _mm256_and_si256(c01, _mm256_setr_epi64x(!0xFFFF, 0, 0, 0)),
            );
            if _mm256_testz_si256(but_the_dc, but_the_dc) != 0 {
                uniform!(r0, to);
            } else {
                transform_corner!([r0, r1, r2, r3], to, pack_eight_words);
            }
            return;
        }
    }
    let ((r4, r5), (r6, r7)) = (two_rows!(c45, 32), two_rows!(c67, 48));
    transform!([r0, r1, r2, r3, r4, r5, r6, r7], to, pack_eight_words);
}

#[target_feature(enable = "sse2")]
fn transform_sse2(coeffs: &[i16; 64], quant: &[u16; 64], to: BlockRows) {
    let [c0, c1, c2, c3] = [
        row::<0, _>(coeffs),
        row::<1, _>(coeffs),
        row::<2, _>(coeffs),
        row::<3, _>(coeffs),
    ];
    let [c4, c5, c6, c7] = [
        row::<4, _>(coeffs),
        row::<5, _>(coeffs),
        row::<6, _>(coeffs),
        row::<7, _>(coeffs),
    ];
    macro_rules! dequantized {
        ($coeffs:expr, $row:literal) => {
            _mm_mullo_epi16(
                $coeffs,
                multipliers!(
                    row::<$row, _>(quant),
                    row::<$row, _>(&SCALES),
                    _mm_setzero_si128(),
                    _mm_mullo_epi16,
                    _mm_mulhi_epu16,
                    _mm_slli_epi16,
                    _mm_srli_epi16,
                    _mm_avg_epu16,
                    _mm_add_epi16
                ),
            )
        };
    }
    let r0: __m128i = dequantized!(c0, 0);
    let r1: __m128i = dequantized!(c1, 1);
    let r2: __m128i = dequantized!(c2, 2);
    let r3: __m128i = dequantized!(c3, 3);
    let below: __m128i = _mm_or_si128(_mm_or_si128(c1, c2), c3);
    let bottom: __m128i = _mm_or_si128(_mm_or_si128(c4, c5), _mm_or_si128(c6, c7));
    let top: __m128i = _mm_or_si128(c0, below);
    if is_zero(_mm_or_si128(bottom, _mm_unpackhi_epi64(top, top))) {
        if is_zero(_mm_or_si128(below, _mm_srli_si128::<2>(c0))) {
            uniform!(r0, to);
        } else {
            transform_corner!([r0, r1, r2, r3], to, _mm_packs_epi16);
        }
        return;
    }
    let r4: __m128i = dequantized!(c4, 4);
    let r5: __m128i = dequantized!(c5, 5);
    let r6: __m128i = dequantized!(c6, 6);
    let r7: __m128i = dequantized!(c7, 7);
    transform!([r0, r1, r2, r3, r4, r5, r6, r7], to, _mm_packs_epi16);
}

#[inline]
#[target_feature(enable = "sse2")]
fn is_zero(v: __m128i) -> bool {
    _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())) == 0xFFFF
}

/// A row of a block or a table in natural order.
#[inline]
#[target_feature(enable = "sse2")]
fn row<const ROW: usize, T>(from: &[T; 64]) -> __m128i {
    const { assert!(ROW < 8 && size_of::<T>() == 2) };
    // SAFETY: reads eight values of 16 bits that lie inside the array (asserted
    // above); the load has no alignment need.
    unsafe { _mm_loadu_si128(from.as_ptr().add(8 * ROW).cast()) }
}

//! Reduced-size IDCT for scaled decoding: 4x4 (1/2 scale) and 2x2 (1/4 scale).
//!
//! `sse2_*` port libjpeg-turbo's `jidctred-sse2.asm` operation by operation:
//! 16-bit products, `pmaddwd` sums in 32 bits, saturating packs, and the
//! wrapping shortcut for blocks without AC terms. `avx2_idct_4x4_strided`
//! computes the same sums two rows at a time, so both tiers and C's kernel
//! agree on every input, corrupt ones included.
//!
//! The scalar kernels in `decode/idct_scaled.rs` give the same samples for
//! every block an encoder can produce. The first pass multiplies a column by
//! constants whose Euclidean norm is 32768 / 4096 = 8 (4x4) or 5.66 (2x2), so
//! no 16-bit lane overflows while the norm of the dequantized block is below
//! 4095. 8-bit samples give a norm of at most 1024, and rounding to a multiple
//! of the quantizer at most doubles a coefficient.

use core::arch::x86_64::*;
use core::mem::size_of;

const CONST_BITS: i32 = 13;
const PASS1_BITS: i32 = 2;

const DESCALE_P1_4: i32 = CONST_BITS - PASS1_BITS + 1;
const DESCALE_P2_4: i32 = CONST_BITS + PASS1_BITS + 3 + 1;
const DESCALE_P1_2: i32 = CONST_BITS - PASS1_BITS + 2;
const DESCALE_P2_2: i32 = CONST_BITS + PASS1_BITS + 3 + 2;

// 4x4 constants. ONE is 1.0 one bit up, as the even part of `jidctred.c` has it.
const ONE: i16 = 1 << (CONST_BITS + 1);
const F_0_211: i16 = 1730;
const F_0_509: i16 = 4176;
const F_0_601: i16 = 4926;
const F_0_765: i16 = 6270;
const F_0_899: i16 = 7373;
const F_1_061: i16 = 8697;
const F_1_451: i16 = 11893;
const F_1_847: i16 = 15137;
const F_2_172: i16 = 17799;
const F_2_562: i16 = 20995;

// 2x2 constants.
const F_0_720: i16 = 5906;
const F_0_850: i16 = 6967;
const F_1_272: i16 = 10426;
const F_3_624: i16 = 29692;

/// `a` and `b` side by side in one 32-bit lane, `a` low, for `pmaddwd`.
const fn pair(a: i16, b: i16) -> i32 {
    ((b as u16 as u32) << 16 | a as u16 as u32) as i32
}

/// Row `row` of a block of 16-bit values.
#[target_feature(enable = "sse2")]
#[inline]
fn load_row<T>(block: &[T; 64], row: usize) -> __m128i {
    const { assert!(size_of::<T>() == 2) };
    let row: &[T] = &block[8 * row..8 * row + 8];
    // SAFETY: the slice holds eight 16-bit values, and the load has no
    // alignment requirement.
    unsafe { _mm_loadu_si128(row.as_ptr() as *const __m128i) }
}

/// Rows `row` and `row + 1` of a block of 16-bit values.
#[target_feature(enable = "avx2")]
#[inline]
fn load_two_rows<T>(block: &[T; 64], row: usize) -> __m256i {
    const { assert!(size_of::<T>() == 2) };
    let rows: &[T] = &block[8 * row..8 * row + 16];
    // SAFETY: the slice holds sixteen 16-bit values, and the load has no
    // alignment requirement.
    unsafe { _mm256_loadu_si256(rows.as_ptr() as *const __m256i) }
}

/// Row `row` of the dequantized block, products wrapped to 16 bits.
#[target_feature(enable = "sse2")]
#[inline]
fn dequantized_row(coeffs: &[i16; 64], quant: &[u16; 64], row: usize) -> __m128i {
    _mm_mullo_epi16(load_row(coeffs, row), load_row(quant, row))
}

/// Store the four rows of `block` as 32-bit words `stride` bytes apart.
///
/// # Safety
/// `output` must point to at least `3 * stride + 4` writable bytes.
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn store_4x4(block: __m128i, output: *mut u8, stride: usize) {
    (output as *mut i32).write_unaligned(_mm_cvtsi128_si32(block));
    (output.add(stride) as *mut i32).write_unaligned(_mm_cvtsi128_si32(_mm_srli_si128::<4>(block)));
    (output.add(2 * stride) as *mut i32)
        .write_unaligned(_mm_cvtsi128_si32(_mm_srli_si128::<8>(block)));
    (output.add(3 * stride) as *mut i32)
        .write_unaligned(_mm_cvtsi128_si32(_mm_srli_si128::<12>(block)));
}

/// The first pass of the 4x4 IDCT on four columns: output rows 0 to 3 in
/// 32 bits. `r13`, `r57` and `r26` hold two rows each, interleaved.
#[target_feature(enable = "sse2")]
#[inline]
fn columns_4x4(
    r0: __m128i,
    r13: __m128i,
    r57: __m128i,
    r26: __m128i,
    descale: __m128i,
) -> [__m128i; 4] {
    // Odd part
    let tmp2: __m128i = _mm_add_epi32(
        _mm_madd_epi16(r13, _mm_set1_epi32(pair(F_2_562, F_0_899))),
        _mm_madd_epi16(r57, _mm_set1_epi32(pair(-F_0_601, -F_0_509))),
    );
    let tmp0: __m128i = _mm_add_epi32(
        _mm_madd_epi16(r13, _mm_set1_epi32(pair(F_1_061, -F_2_172))),
        _mm_madd_epi16(r57, _mm_set1_epi32(pair(F_1_451, -F_0_211))),
    );
    // Even part, with the rounding term of the descale already in it
    let even: __m128i = _mm_madd_epi16(r26, _mm_set1_epi32(pair(F_1_847, -F_0_765)));
    let dc: __m128i = _mm_add_epi32(r0, descale);
    let tmp10: __m128i = _mm_add_epi32(dc, even);
    let tmp12: __m128i = _mm_sub_epi32(dc, even);
    [
        _mm_add_epi32(tmp10, tmp2),
        _mm_add_epi32(tmp12, tmp0),
        _mm_sub_epi32(tmp12, tmp0),
        _mm_sub_epi32(tmp10, tmp2),
    ]
}

/// 4x4 IDCT for 1/2 scale decode, rows `stride` bytes apart
/// (`jsimd_idct_4x4_sse2`).
///
/// # Safety
/// `output` must point to at least `3 * stride + 4` writable bytes. SSE2 is
/// part of the x86-64 baseline.
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn sse2_idct_4x4_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    output: *mut u8,
    stride: usize,
) {
    // Row 4 does not contribute to a 4x4 block.
    let zero: __m128i = _mm_setzero_si128();
    let row0: __m128i = dequantized_row(coeffs, quant, 0);
    let mut any_ac: __m128i = zero;
    for row in [1, 2, 3, 5, 6, 7] {
        any_ac = _mm_or_si128(any_ac, load_row(coeffs, row));
    }

    let rows: [__m128i; 4] = if _mm_movemask_epi8(_mm_cmpeq_epi8(any_ac, zero)) == 0xFFFF {
        // C scales these columns in 16-bit lanes, which wrap.
        [_mm_slli_epi16::<PASS1_BITS>(row0); 4]
    } else {
        let row1: __m128i = dequantized_row(coeffs, quant, 1);
        let row2: __m128i = dequantized_row(coeffs, quant, 2);
        let row3: __m128i = dequantized_row(coeffs, quant, 3);
        let row5: __m128i = dequantized_row(coeffs, quant, 5);
        let row6: __m128i = dequantized_row(coeffs, quant, 6);
        let row7: __m128i = dequantized_row(coeffs, quant, 7);
        let descale: __m128i = _mm_set1_epi32(1 << (DESCALE_P1_4 - 1));
        // Interleaving below zeros is a shift by 16; two back leave 14.
        const DC: i32 = 16 - CONST_BITS - 1;
        let left: [__m128i; 4] = columns_4x4(
            _mm_srai_epi32::<DC>(_mm_unpacklo_epi16(zero, row0)),
            _mm_unpacklo_epi16(row1, row3),
            _mm_unpacklo_epi16(row5, row7),
            _mm_unpacklo_epi16(row2, row6),
            descale,
        );
        let right: [__m128i; 4] = columns_4x4(
            _mm_srai_epi32::<DC>(_mm_unpackhi_epi16(zero, row0)),
            _mm_unpackhi_epi16(row1, row3),
            _mm_unpackhi_epi16(row5, row7),
            _mm_unpackhi_epi16(row2, row6),
            descale,
        );
        [
            _mm_packs_epi32(
                _mm_srai_epi32::<DESCALE_P1_4>(left[0]),
                _mm_srai_epi32::<DESCALE_P1_4>(right[0]),
            ),
            _mm_packs_epi32(
                _mm_srai_epi32::<DESCALE_P1_4>(left[1]),
                _mm_srai_epi32::<DESCALE_P1_4>(right[1]),
            ),
            _mm_packs_epi32(
                _mm_srai_epi32::<DESCALE_P1_4>(left[2]),
                _mm_srai_epi32::<DESCALE_P1_4>(right[2]),
            ),
            _mm_packs_epi32(
                _mm_srai_epi32::<DESCALE_P1_4>(left[3]),
                _mm_srai_epi32::<DESCALE_P1_4>(right[3]),
            ),
        ]
    };

    // Transpose: every register holds two columns of four samples.
    let lo_01: __m128i = _mm_unpacklo_epi16(rows[0], rows[1]);
    let hi_01: __m128i = _mm_unpackhi_epi16(rows[0], rows[1]);
    let lo_23: __m128i = _mm_unpacklo_epi16(rows[2], rows[3]);
    let hi_23: __m128i = _mm_unpackhi_epi16(rows[2], rows[3]);
    let cols_01: __m128i = _mm_unpacklo_epi32(lo_01, lo_23);
    let cols_23: __m128i = _mm_unpackhi_epi32(lo_01, lo_23);
    let cols_45: __m128i = _mm_unpacklo_epi32(hi_01, hi_23);
    let cols_67: __m128i = _mm_unpackhi_epi32(hi_01, hi_23);

    // Second pass, four rows at once
    const DC: i32 = 16 - CONST_BITS - 1;
    let out: [__m128i; 4] = columns_4x4(
        _mm_srai_epi32::<DC>(_mm_unpacklo_epi16(zero, cols_01)),
        _mm_unpackhi_epi16(cols_01, cols_23),
        _mm_unpackhi_epi16(cols_45, cols_67),
        _mm_unpacklo_epi16(cols_23, cols_67),
        _mm_set1_epi32(1 << (DESCALE_P2_4 - 1)),
    );
    let cols_02: __m128i = _mm_packs_epi32(
        _mm_srai_epi32::<DESCALE_P2_4>(out[0]),
        _mm_srai_epi32::<DESCALE_P2_4>(out[2]),
    );
    let cols_13: __m128i = _mm_packs_epi32(
        _mm_srai_epi32::<DESCALE_P2_4>(out[1]),
        _mm_srai_epi32::<DESCALE_P2_4>(out[3]),
    );
    let pairs_01: __m128i = _mm_unpacklo_epi16(cols_02, cols_13);
    let pairs_23: __m128i = _mm_unpackhi_epi16(cols_02, cols_13);
    let samples: __m128i = _mm_packs_epi16(
        _mm_unpacklo_epi32(pairs_01, pairs_23),
        _mm_unpackhi_epi32(pairs_01, pairs_23),
    );
    store_4x4(_mm_add_epi8(samples, _mm_set1_epi8(-128)), output, stride);
}

/// `pmaddwd` constants: the pair `low` in the low 128 bits, `high` above.
#[target_feature(enable = "avx2")]
#[inline]
fn pairs(low: (i16, i16), high: (i16, i16)) -> __m256i {
    let (low, high) = (pair(low.0, low.1), pair(high.0, high.1));
    _mm256_setr_epi32(low, low, low, low, high, high, high, high)
}

/// [`sse2_idct_4x4_strided`] with two rows of coefficients in every register.
/// The sums are the same modulo 2^32 and are narrowed at the same points.
///
/// # Safety
/// Requires AVX2. `output` must point to at least `3 * stride + 4` writable
/// bytes.
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn avx2_idct_4x4_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    output: *mut u8,
    stride: usize,
) {
    let c01: __m256i = load_two_rows(coeffs, 0);
    let c23: __m256i = load_two_rows(coeffs, 2);
    let c45: __m256i = load_two_rows(coeffs, 4);
    let c67: __m256i = load_two_rows(coeffs, 6);

    // Rows 1 to 7 without the unused row 4. C has a shortcut that wraps where
    // the sums below saturate, so leave such a block to the port of C.
    let odd_rows: __m256i = _mm256_setr_epi32(0, 0, 0, 0, -1, -1, -1, -1);
    let any_ac: __m256i = _mm256_or_si256(
        _mm256_or_si256(c23, c67),
        _mm256_and_si256(_mm256_or_si256(c01, c45), odd_rows),
    );
    if _mm256_testz_si256(any_ac, any_ac) != 0 {
        return sse2_idct_4x4_strided(coeffs, quant, output, stride);
    }

    let r01: __m256i = _mm256_mullo_epi16(c01, load_two_rows(quant, 0));
    let r23: __m256i = _mm256_mullo_epi16(c23, load_two_rows(quant, 2));
    let r45: __m256i = _mm256_mullo_epi16(c45, load_two_rows(quant, 4));
    let r67: __m256i = _mm256_mullo_epi16(c67, load_two_rows(quant, 6));

    // First pass. Low halves: rows 0, 2 or 4, 6; high halves: 1, 3 or 5, 7.
    // The `a` constants give output rows 0 and 3, the `b` constants 1 and 2.
    let a_0123: __m256i = pairs((ONE, F_1_847), (F_2_562, F_0_899));
    let a_4567: __m256i = pairs((0, -F_0_765), (-F_0_601, -F_0_509));
    let b_0123: __m256i = pairs((ONE, -F_1_847), (F_1_061, -F_2_172));
    let b_4567: __m256i = pairs((0, F_0_765), (F_1_451, -F_0_211));
    let left_0123: __m256i = _mm256_unpacklo_epi16(r01, r23);
    let right_0123: __m256i = _mm256_unpackhi_epi16(r01, r23);
    let left_4567: __m256i = _mm256_unpacklo_epi16(r45, r67);
    let right_4567: __m256i = _mm256_unpackhi_epi16(r45, r67);
    // [tmp10 | tmp2] and [tmp12 | tmp0] of the left and the right four columns
    let left_a: __m256i = _mm256_add_epi32(
        _mm256_madd_epi16(left_0123, a_0123),
        _mm256_madd_epi16(left_4567, a_4567),
    );
    let right_a: __m256i = _mm256_add_epi32(
        _mm256_madd_epi16(right_0123, a_0123),
        _mm256_madd_epi16(right_4567, a_4567),
    );
    let left_b: __m256i = _mm256_add_epi32(
        _mm256_madd_epi16(left_0123, b_0123),
        _mm256_madd_epi16(left_4567, b_4567),
    );
    let right_b: __m256i = _mm256_add_epi32(
        _mm256_madd_epi16(right_0123, b_0123),
        _mm256_madd_epi16(right_4567, b_4567),
    );
    let round: __m256i = _mm256_set1_epi32(1 << (DESCALE_P1_4 - 1));
    let tmp10: __m256i =
        _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(left_a, right_a), round);
    let tmp2: __m256i = _mm256_permute2x128_si256::<0x31>(left_a, right_a);
    let tmp12: __m256i =
        _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(left_b, right_b), round);
    let tmp0: __m256i = _mm256_permute2x128_si256::<0x31>(left_b, right_b);
    let out0: __m256i = _mm256_srai_epi32::<DESCALE_P1_4>(_mm256_add_epi32(tmp10, tmp2));
    let out3: __m256i = _mm256_srai_epi32::<DESCALE_P1_4>(_mm256_sub_epi32(tmp10, tmp2));
    let out1: __m256i = _mm256_srai_epi32::<DESCALE_P1_4>(_mm256_add_epi32(tmp12, tmp0));
    let out2: __m256i = _mm256_srai_epi32::<DESCALE_P1_4>(_mm256_sub_epi32(tmp12, tmp0));

    // Second pass. Odd columns to the low half of each lane, even ones to the
    // high half, then all four rows of a pair of columns side by side.
    let order: __m256i = _mm256_setr_epi8(
        2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13, //
        2, 3, 6, 7, 10, 11, 14, 15, 0, 1, 4, 5, 8, 9, 12, 13,
    );
    let rows_01: __m256i = _mm256_shuffle_epi8(_mm256_packs_epi32(out0, out1), order);
    let rows_23: __m256i = _mm256_shuffle_epi8(_mm256_packs_epi32(out2, out3), order);
    let odd: __m256i = _mm256_unpacklo_epi64(rows_01, rows_23);
    let even: __m256i = _mm256_unpackhi_epi64(rows_01, rows_23);
    // Columns 1, 3 and 0, 2 are in the low halves, 5, 7 and 4, 6 in the high.
    let odd_a: __m256i = _mm256_madd_epi16(odd, pairs((F_2_562, F_0_899), (-F_0_601, -F_0_509)));
    let even_a: __m256i = _mm256_madd_epi16(even, pairs((ONE, F_1_847), (0, -F_0_765)));
    let odd_b: __m256i = _mm256_madd_epi16(odd, pairs((F_1_061, -F_2_172), (F_1_451, -F_0_211)));
    let even_b: __m256i = _mm256_madd_epi16(even, pairs((ONE, -F_1_847), (0, F_0_765)));
    // The two halves of each register still have to be added.
    let half0: __m256i = _mm256_add_epi32(even_a, odd_a);
    let half1: __m256i = _mm256_add_epi32(even_b, odd_b);
    let half2: __m256i = _mm256_sub_epi32(even_b, odd_b);
    let half3: __m256i = _mm256_sub_epi32(even_a, odd_a);
    let round: __m256i = _mm256_set1_epi32(1 << (DESCALE_P2_4 - 1));
    let cols_01: __m256i = _mm256_add_epi32(
        _mm256_permute2x128_si256::<0x20>(half0, half1),
        _mm256_permute2x128_si256::<0x31>(half0, half1),
    );
    let cols_23: __m256i = _mm256_add_epi32(
        _mm256_permute2x128_si256::<0x20>(half2, half3),
        _mm256_permute2x128_si256::<0x31>(half2, half3),
    );
    let cols_01: __m256i = _mm256_srai_epi32::<DESCALE_P2_4>(_mm256_add_epi32(cols_01, round));
    let cols_23: __m256i = _mm256_srai_epi32::<DESCALE_P2_4>(_mm256_add_epi32(cols_23, round));
    // [column 0, column 2 | column 1, column 3], then rows of bytes
    let words: __m256i = _mm256_packs_epi32(cols_01, cols_23);
    let bytes: __m128i = _mm_packs_epi16(
        _mm256_castsi256_si128(words),
        _mm256_extracti128_si256::<1>(words),
    );
    let samples: __m128i = _mm_shuffle_epi8(
        bytes,
        _mm_setr_epi8(0, 8, 4, 12, 1, 9, 5, 13, 2, 10, 6, 14, 3, 11, 7, 15),
    );
    store_4x4(_mm_add_epi8(samples, _mm_set1_epi8(-128)), output, stride);
}

/// 2x2 IDCT for 1/4 scale decode, rows `stride` bytes apart
/// (`jsimd_idct_2x2_sse2`).
///
/// # Safety
/// `output` must point to at least `stride + 2` writable bytes. SSE2 is part
/// of the x86-64 baseline.
#[target_feature(enable = "sse2")]
pub(crate) unsafe fn sse2_idct_2x2_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    output: *mut u8,
    stride: usize,
) {
    // Only rows and columns 0, 1, 3, 5 and 7 contribute to a 2x2 block.
    let k13: __m128i = _mm_set1_epi32(pair(F_3_624, -F_1_272));
    let k57: __m128i = _mm_set1_epi32(pair(F_0_850, -F_0_720));
    let odd_words: __m128i = _mm_set1_epi32(0xFFFF_0000_u32 as i32);

    // First pass, odd part
    let row1: __m128i = dequantized_row(coeffs, quant, 1);
    let row3: __m128i = dequantized_row(coeffs, quant, 3);
    let row5: __m128i = dequantized_row(coeffs, quant, 5);
    let row7: __m128i = dequantized_row(coeffs, quant, 7);
    // Lane 0: column 0
    let tmp0_first: __m128i = _mm_add_epi32(
        _mm_madd_epi16(_mm_unpacklo_epi16(row1, row3), k13),
        _mm_madd_epi16(_mm_unpacklo_epi16(row5, row7), k57),
    );
    // Columns 1, 3, 5 and 7
    let r13: __m128i = _mm_or_si128(_mm_srli_epi32::<16>(row1), _mm_and_si128(row3, odd_words));
    let r57: __m128i = _mm_or_si128(_mm_srli_epi32::<16>(row5), _mm_and_si128(row7, odd_words));
    let tmp0: __m128i = _mm_add_epi32(_mm_madd_epi16(r13, k13), _mm_madd_epi16(r57, k57));

    // First pass, even part: a shift by 16 and one back leave CONST_BITS + 2
    const DC: i32 = 16 - CONST_BITS - 2;
    let row0: __m128i = dequantized_row(coeffs, quant, 0);
    let tmp10_first: __m128i = _mm_srai_epi32::<DC>(_mm_slli_epi32::<16>(row0));
    let tmp10: __m128i = _mm_srai_epi32::<DC>(_mm_and_si128(row0, odd_words));

    let round: __m128i = _mm_set1_epi32(1 << (DESCALE_P1_2 - 1));
    let descale =
        |v: __m128i| -> __m128i { _mm_srai_epi32::<DESCALE_P1_2>(_mm_add_epi32(v, round)) };
    let a: __m128i = _mm_add_epi32(tmp10, tmp0);
    let b: __m128i = _mm_sub_epi32(tmp10, tmp0);
    let col0: __m128i = descale(_mm_unpacklo_epi32(
        _mm_add_epi32(tmp10_first, tmp0_first),
        _mm_sub_epi32(tmp10_first, tmp0_first),
    ));
    let cols_13: __m128i = descale(_mm_unpacklo_epi64(a, b));
    let cols_57: __m128i = descale(_mm_unpackhi_epi64(a, b));

    // Second pass, both rows at once
    let tmp0: __m128i = _mm_add_epi32(
        _mm_madd_epi16(_mm_packs_epi32(cols_13, cols_13), k13),
        _mm_madd_epi16(_mm_packs_epi32(cols_57, cols_57), k57),
    );
    let tmp10: __m128i = _mm_slli_epi32::<{ CONST_BITS + 2 }>(col0);
    let out: __m128i = _mm_unpacklo_epi32(_mm_add_epi32(tmp10, tmp0), _mm_sub_epi32(tmp10, tmp0));
    let out: __m128i =
        _mm_srai_epi32::<DESCALE_P2_2>(_mm_add_epi32(out, _mm_set1_epi32(1 << (DESCALE_P2_2 - 1))));
    let words: __m128i = _mm_packs_epi32(out, out);
    let samples: __m128i = _mm_add_epi8(_mm_packs_epi16(words, words), _mm_set1_epi8(-128));
    let samples: u32 = _mm_cvtsi128_si32(samples) as u32;
    (output as *mut u16).write_unaligned(samples as u16);
    (output.add(stride) as *mut u16).write_unaligned((samples >> 16) as u16);
}

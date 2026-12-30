//! Reduced-size IDCT for scaled decoding: 4x4 (1/2 scale) and 2x2 (1/4 scale).
//!
//! The simd128 form of `simd/x86_64/idct_scaled.rs`, which ports
//! libjpeg-turbo's `jidctred-sse2.asm`: 16-bit products, `i32x4.dot_i16x8_s`
//! sums in 32 bits, saturating narrows, and the wrapping shortcut for blocks
//! without AC terms. libjpeg-turbo has no kernels for WebAssembly, so its
//! SSE2 code is the reference for corrupt blocks too.
//!
//! The scalar kernels in `decode/idct_scaled.rs` give the same samples for
//! every block an encoder can produce. The first pass multiplies a column by
//! constants whose Euclidean norm is 32768 / 4096 = 8 (4x4) or 5.66 (2x2), so
//! no 16-bit lane overflows while the norm of the dequantized block is below
//! 4095. 8-bit samples give a norm of at most 1024, and rounding to a multiple
//! of the quantizer at most doubles a coefficient.

#[cfg(target_arch = "wasm32")]
use core::arch::wasm32::*;

const CONST_BITS: u32 = 13;
const PASS1_BITS: u32 = 2;

const DESCALE_P1_4: u32 = CONST_BITS - PASS1_BITS + 1;
const DESCALE_P2_4: u32 = CONST_BITS + PASS1_BITS + 3 + 1;
const DESCALE_P1_2: u32 = CONST_BITS - PASS1_BITS + 2;
const DESCALE_P2_2: u32 = CONST_BITS + PASS1_BITS + 3 + 2;

// 4x4 constants.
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

/// `a` and `b` side by side in every 32-bit lane, `a` low, for the dot product.
#[inline(always)]
fn pairs(a: i16, b: i16) -> v128 {
    i16x8(a, b, a, b, a, b, a, b)
}

#[inline(always)]
fn unpacklo_epi16(a: v128, b: v128) -> v128 {
    i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b)
}

#[inline(always)]
fn unpackhi_epi16(a: v128, b: v128) -> v128 {
    i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b)
}

#[inline(always)]
fn unpacklo_epi32(a: v128, b: v128) -> v128 {
    i32x4_shuffle::<0, 4, 1, 5>(a, b)
}

#[inline(always)]
fn unpackhi_epi32(a: v128, b: v128) -> v128 {
    i32x4_shuffle::<2, 6, 3, 7>(a, b)
}

/// Row `row` of the dequantized block, products wrapped to 16 bits.
#[inline(always)]
fn dequantized_row(coeffs: &[i16; 64], quant: &[u16; 64], row: usize) -> v128 {
    let coeffs: &[i16] = &coeffs[8 * row..8 * row + 8];
    let quant: &[u16] = &quant[8 * row..8 * row + 8];
    // SAFETY: both slices hold eight 16-bit values, and `v128.load` has no
    // alignment requirement.
    unsafe {
        i16x8_mul(
            v128_load(coeffs.as_ptr() as *const v128),
            v128_load(quant.as_ptr() as *const v128),
        )
    }
}

/// The first pass of the 4x4 IDCT on four columns: output rows 0 to 3 in
/// 32 bits. `r13`, `r57` and `r26` hold two rows each, interleaved.
#[inline(always)]
fn columns_4x4(r0: v128, r13: v128, r57: v128, r26: v128, descale: v128) -> [v128; 4] {
    // Odd part
    let tmp2: v128 = i32x4_add(
        i32x4_dot_i16x8(r13, pairs(F_2_562, F_0_899)),
        i32x4_dot_i16x8(r57, pairs(-F_0_601, -F_0_509)),
    );
    let tmp0: v128 = i32x4_add(
        i32x4_dot_i16x8(r13, pairs(F_1_061, -F_2_172)),
        i32x4_dot_i16x8(r57, pairs(F_1_451, -F_0_211)),
    );
    // Even part, with the rounding term of the descale already in it
    let even: v128 = i32x4_dot_i16x8(r26, pairs(F_1_847, -F_0_765));
    let dc: v128 = i32x4_add(r0, descale);
    let tmp10: v128 = i32x4_add(dc, even);
    let tmp12: v128 = i32x4_sub(dc, even);
    [
        i32x4_add(tmp10, tmp2),
        i32x4_add(tmp12, tmp0),
        i32x4_sub(tmp12, tmp0),
        i32x4_sub(tmp10, tmp2),
    ]
}

/// 4x4 IDCT for 1/2 scale decode, rows `stride` bytes apart.
///
/// # Safety
/// `output` must point to at least `3 * stride + 4` writable bytes.
#[target_feature(enable = "simd128")]
pub(crate) unsafe fn wasm_idct_4x4_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    output: *mut u8,
    stride: usize,
) {
    // Row 4 does not contribute to a 4x4 block.
    let row0: v128 = dequantized_row(coeffs, quant, 0);
    let mut any_ac: v128 = i32x4_splat(0);
    for row in [1, 2, 3, 5, 6, 7] {
        any_ac = v128_or(
            any_ac,
            v128_load(coeffs.as_ptr().add(8 * row) as *const v128),
        );
    }

    let rows: [v128; 4] = if !v128_any_true(any_ac) {
        // The reference scales these columns in 16-bit lanes, which wrap.
        [i16x8_shl(row0, PASS1_BITS); 4]
    } else {
        let row1: v128 = dequantized_row(coeffs, quant, 1);
        let row2: v128 = dequantized_row(coeffs, quant, 2);
        let row3: v128 = dequantized_row(coeffs, quant, 3);
        let row5: v128 = dequantized_row(coeffs, quant, 5);
        let row6: v128 = dequantized_row(coeffs, quant, 6);
        let row7: v128 = dequantized_row(coeffs, quant, 7);
        let descale: v128 = i32x4_splat(1 << (DESCALE_P1_4 - 1));
        let left: [v128; 4] = columns_4x4(
            i32x4_shl(i32x4_extend_low_i16x8(row0), CONST_BITS + 1),
            unpacklo_epi16(row1, row3),
            unpacklo_epi16(row5, row7),
            unpacklo_epi16(row2, row6),
            descale,
        );
        let right: [v128; 4] = columns_4x4(
            i32x4_shl(i32x4_extend_high_i16x8(row0), CONST_BITS + 1),
            unpackhi_epi16(row1, row3),
            unpackhi_epi16(row5, row7),
            unpackhi_epi16(row2, row6),
            descale,
        );
        [
            i16x8_narrow_i32x4(
                i32x4_shr(left[0], DESCALE_P1_4),
                i32x4_shr(right[0], DESCALE_P1_4),
            ),
            i16x8_narrow_i32x4(
                i32x4_shr(left[1], DESCALE_P1_4),
                i32x4_shr(right[1], DESCALE_P1_4),
            ),
            i16x8_narrow_i32x4(
                i32x4_shr(left[2], DESCALE_P1_4),
                i32x4_shr(right[2], DESCALE_P1_4),
            ),
            i16x8_narrow_i32x4(
                i32x4_shr(left[3], DESCALE_P1_4),
                i32x4_shr(right[3], DESCALE_P1_4),
            ),
        ]
    };

    // Transpose: every register holds two columns of four samples.
    let lo_01: v128 = unpacklo_epi16(rows[0], rows[1]);
    let hi_01: v128 = unpackhi_epi16(rows[0], rows[1]);
    let lo_23: v128 = unpacklo_epi16(rows[2], rows[3]);
    let hi_23: v128 = unpackhi_epi16(rows[2], rows[3]);
    let cols_01: v128 = unpacklo_epi32(lo_01, lo_23);
    let cols_23: v128 = unpackhi_epi32(lo_01, lo_23);
    let cols_45: v128 = unpacklo_epi32(hi_01, hi_23);
    let cols_67: v128 = unpackhi_epi32(hi_01, hi_23);

    // Second pass, four rows at once
    let out: [v128; 4] = columns_4x4(
        i32x4_shl(i32x4_extend_low_i16x8(cols_01), CONST_BITS + 1),
        unpackhi_epi16(cols_01, cols_23),
        unpackhi_epi16(cols_45, cols_67),
        unpacklo_epi16(cols_23, cols_67),
        i32x4_splat(1 << (DESCALE_P2_4 - 1)),
    );
    let cols_01: v128 = i16x8_narrow_i32x4(
        i32x4_shr(out[0], DESCALE_P2_4),
        i32x4_shr(out[1], DESCALE_P2_4),
    );
    let cols_23: v128 = i16x8_narrow_i32x4(
        i32x4_shr(out[2], DESCALE_P2_4),
        i32x4_shr(out[3], DESCALE_P2_4),
    );
    let bytes: v128 = i8x16_add(i8x16_narrow_i16x8(cols_01, cols_23), i8x16_splat(-128));
    let samples: v128 =
        i8x16_shuffle::<0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15>(bytes, bytes);
    v128_store32_lane::<0>(samples, output as *mut u32);
    v128_store32_lane::<1>(samples, output.add(stride) as *mut u32);
    v128_store32_lane::<2>(samples, output.add(2 * stride) as *mut u32);
    v128_store32_lane::<3>(samples, output.add(3 * stride) as *mut u32);
}

/// 2x2 IDCT for 1/4 scale decode, rows `stride` bytes apart.
///
/// # Safety
/// `output` must point to at least `stride + 2` writable bytes.
#[target_feature(enable = "simd128")]
pub(crate) unsafe fn wasm_idct_2x2_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    output: *mut u8,
    stride: usize,
) {
    // Only rows and columns 0, 1, 3, 5 and 7 contribute to a 2x2 block.
    let k13: v128 = pairs(F_3_624, -F_1_272);
    let k57: v128 = pairs(F_0_850, -F_0_720);
    let row0: v128 = dequantized_row(coeffs, quant, 0);
    let row1: v128 = dequantized_row(coeffs, quant, 1);
    let row3: v128 = dequantized_row(coeffs, quant, 3);
    let row5: v128 = dequantized_row(coeffs, quant, 5);
    let row7: v128 = dequantized_row(coeffs, quant, 7);

    // First pass, odd part: column 0 in lane 0, then columns 1, 3, 5 and 7
    let tmp0_first: v128 = i32x4_add(
        i32x4_dot_i16x8(unpacklo_epi16(row1, row3), k13),
        i32x4_dot_i16x8(unpacklo_epi16(row5, row7), k57),
    );
    let tmp0: v128 = i32x4_add(
        i32x4_dot_i16x8(i16x8_shuffle::<1, 9, 3, 11, 5, 13, 7, 15>(row1, row3), k13),
        i32x4_dot_i16x8(i16x8_shuffle::<1, 9, 3, 11, 5, 13, 7, 15>(row5, row7), k57),
    );
    // First pass, even part
    let tmp10_first: v128 = i32x4_shl(i32x4_extend_low_i16x8(row0), CONST_BITS + 2);
    let tmp10: v128 = i32x4_shl(i32x4_shr(row0, 16), CONST_BITS + 2);

    let round: v128 = i32x4_splat(1 << (DESCALE_P1_2 - 1));
    let a: v128 = i32x4_add(tmp10, tmp0);
    let b: v128 = i32x4_sub(tmp10, tmp0);
    let col0: v128 = unpacklo_epi32(
        i32x4_add(tmp10_first, tmp0_first),
        i32x4_sub(tmp10_first, tmp0_first),
    );
    let col0: v128 = i32x4_shr(i32x4_add(col0, round), DESCALE_P1_2);
    let cols_13: v128 = i32x4_shuffle::<0, 1, 4, 5>(a, b);
    let cols_13: v128 = i32x4_shr(i32x4_add(cols_13, round), DESCALE_P1_2);
    let cols_57: v128 = i32x4_shuffle::<2, 3, 6, 7>(a, b);
    let cols_57: v128 = i32x4_shr(i32x4_add(cols_57, round), DESCALE_P1_2);

    // Second pass, both rows at once
    let tmp0: v128 = i32x4_add(
        i32x4_dot_i16x8(i16x8_narrow_i32x4(cols_13, cols_13), k13),
        i32x4_dot_i16x8(i16x8_narrow_i32x4(cols_57, cols_57), k57),
    );
    let tmp10: v128 = i32x4_shl(col0, CONST_BITS + 2);
    let out: v128 = unpacklo_epi32(i32x4_add(tmp10, tmp0), i32x4_sub(tmp10, tmp0));
    let out: v128 = i32x4_shr(
        i32x4_add(out, i32x4_splat(1 << (DESCALE_P2_2 - 1))),
        DESCALE_P2_2,
    );
    let words: v128 = i16x8_narrow_i32x4(out, out);
    let samples: v128 = i8x16_add(i8x16_narrow_i16x8(words, words), i8x16_splat(-128));
    v128_store16_lane::<0>(samples, output as *mut u16);
    v128_store16_lane::<1>(samples, output.add(stride) as *mut u16);
}

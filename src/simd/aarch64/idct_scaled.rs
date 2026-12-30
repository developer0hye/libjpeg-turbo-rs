//! NEON-accelerated reduced-size IDCT variants for scaled JPEG decoding.
//!
//! Port of libjpeg-turbo's `jidctred-neon.c`. Produces smaller output blocks
//! from 8x8 DCT coefficients:
//! - `neon_idct_4x4_strided`: 4x4 output (1/2 scale)
//! - `neon_idct_2x2_strided`: 2x2 output (1/4 scale)
//!
//! Each function combines dequantization, IDCT, level-shift (+128), and
//! clamping, and stores its rows `stride` bytes apart. The arithmetic is C's
//! for every input: products are taken in 16-bit lanes and the first pass is
//! narrowed by truncation, so a corrupt block becomes what C's kernel for the
//! same processor makes of it.
//!
//! The scalar kernels in `decode/idct_scaled.rs` give the same samples for
//! every block an encoder can produce. The first pass multiplies a column by
//! constants whose Euclidean norm is 32768 / 4096 = 8 (4x4) or 5.66 (2x2), so
//! no 16-bit lane overflows while the norm of the dequantized block is below
//! 4095. 8-bit samples give a norm of at most 1024, and rounding to a multiple
//! of the quantizer at most doubles a coefficient.

use core::arch::aarch64::*;

const CONST_BITS: i32 = 13;
const PASS1_BITS: i32 = 2;
const CENTERJSAMPLE: i16 = 128;

// 4x4 IDCT constants (from jidctred-neon.c)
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

// 2x2 IDCT constants (from jidctred-neon.c)
const F_0_720: i16 = 5906;
const F_0_850: i16 = 6967;
const F_1_272: i16 = 10426;
const F_3_624: i16 = 29692;

/// 4x4 IDCT constants packed for NEON lane-indexed multiply.
/// Layout: [F_1_847, -F_0_765, -F_0_211, F_1_451, -F_2_172, F_1_061, -F_0_509, -F_0_601,
///          F_0_899, F_2_562, 0, 0]
#[repr(align(16))]
struct Idct4x4Consts {
    data: [i16; 12],
}

const IDCT_4X4_CONSTS: Idct4x4Consts = Idct4x4Consts {
    data: [
        F_1_847,
        -(F_0_765 as i32) as i16,
        -(F_0_211 as i32) as i16,
        F_1_451,
        -(F_2_172 as i32) as i16,
        F_1_061,
        -(F_0_509 as i32) as i16,
        -(F_0_601 as i32) as i16,
        F_0_899,
        F_2_562,
        0,
        0,
    ],
};

/// 2x2 IDCT constants packed for NEON lane-indexed multiply.
/// Layout: [-F_0_720, F_0_850, -F_1_272, F_3_624]
#[repr(align(16))]
struct Idct2x2Consts {
    data: [i16; 4],
}

const IDCT_2X2_CONSTS: Idct2x2Consts = Idct2x2Consts {
    data: [
        -(F_0_720 as i32) as i16,
        F_0_850,
        -(F_1_272 as i32) as i16,
        F_3_624,
    ],
};

/// 4x4 IDCT for 1/2 scale decode, rows `stride` bytes apart.
///
/// Follows `jsimd_idct_4x4_neon` from libjpeg-turbo without its shortcuts for
/// halves whose AC terms are zero: they give the same samples, and the decoder
/// has already filled the blocks it knows to be flat.
///
/// # Safety
/// `output` must point to at least `3 * stride + 4` writable bytes. NEON is
/// mandatory on aarch64.
#[target_feature(enable = "neon")]
#[inline]
pub(crate) unsafe fn neon_idct_4x4_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    output: *mut u8,
    stride: usize,
) {
    // Row 4 does not contribute to a 4x4 block.
    let cptr: *const i16 = coeffs.as_ptr();
    let qptr: *const i16 = quant.as_ptr() as *const i16;
    let row0: int16x8_t = vmulq_s16(vld1q_s16(cptr), vld1q_s16(qptr));
    let row1: int16x8_t = vmulq_s16(vld1q_s16(cptr.add(8)), vld1q_s16(qptr.add(8)));
    let row2: int16x8_t = vmulq_s16(vld1q_s16(cptr.add(16)), vld1q_s16(qptr.add(16)));
    let row3: int16x8_t = vmulq_s16(vld1q_s16(cptr.add(24)), vld1q_s16(qptr.add(24)));
    let row5: int16x8_t = vmulq_s16(vld1q_s16(cptr.add(40)), vld1q_s16(qptr.add(40)));
    let row6: int16x8_t = vmulq_s16(vld1q_s16(cptr.add(48)), vld1q_s16(qptr.add(48)));
    let row7: int16x8_t = vmulq_s16(vld1q_s16(cptr.add(56)), vld1q_s16(qptr.add(56)));

    let consts0: int16x4_t = vld1_s16(IDCT_4X4_CONSTS.data.as_ptr());
    let consts1: int16x4_t = vld1_s16(IDCT_4X4_CONSTS.data.as_ptr().add(4));
    let consts2: int16x4_t = vld1_s16(IDCT_4X4_CONSTS.data.as_ptr().add(8));

    // First pass, even part
    let tmp0_l: int32x4_t = vshll_n_s16::<{ CONST_BITS + 1 }>(vget_low_s16(row0));
    let tmp0_h: int32x4_t = vshll_high_n_s16::<{ CONST_BITS + 1 }>(row0);
    let mut tmp2_l: int32x4_t = vmull_lane_s16::<0>(vget_low_s16(row2), consts0);
    let mut tmp2_h: int32x4_t = vmull_high_lane_s16::<0>(row2, consts0);
    tmp2_l = vmlal_lane_s16::<1>(tmp2_l, vget_low_s16(row6), consts0);
    tmp2_h = vmlal_high_lane_s16::<1>(tmp2_h, row6, consts0);
    let tmp10_l: int32x4_t = vaddq_s32(tmp0_l, tmp2_l);
    let tmp10_h: int32x4_t = vaddq_s32(tmp0_h, tmp2_h);
    let tmp12_l: int32x4_t = vsubq_s32(tmp0_l, tmp2_l);
    let tmp12_h: int32x4_t = vsubq_s32(tmp0_h, tmp2_h);

    // First pass, odd part
    let mut tmp0_l: int32x4_t = vmull_lane_s16::<2>(vget_low_s16(row7), consts0);
    tmp0_l = vmlal_lane_s16::<3>(tmp0_l, vget_low_s16(row5), consts0);
    tmp0_l = vmlal_lane_s16::<0>(tmp0_l, vget_low_s16(row3), consts1);
    tmp0_l = vmlal_lane_s16::<1>(tmp0_l, vget_low_s16(row1), consts1);
    let mut tmp0_h: int32x4_t = vmull_high_lane_s16::<2>(row7, consts0);
    tmp0_h = vmlal_high_lane_s16::<3>(tmp0_h, row5, consts0);
    tmp0_h = vmlal_high_lane_s16::<0>(tmp0_h, row3, consts1);
    tmp0_h = vmlal_high_lane_s16::<1>(tmp0_h, row1, consts1);
    let mut tmp2_l: int32x4_t = vmull_lane_s16::<2>(vget_low_s16(row7), consts1);
    tmp2_l = vmlal_lane_s16::<3>(tmp2_l, vget_low_s16(row5), consts1);
    tmp2_l = vmlal_lane_s16::<0>(tmp2_l, vget_low_s16(row3), consts2);
    tmp2_l = vmlal_lane_s16::<1>(tmp2_l, vget_low_s16(row1), consts2);
    let mut tmp2_h: int32x4_t = vmull_high_lane_s16::<2>(row7, consts1);
    tmp2_h = vmlal_high_lane_s16::<3>(tmp2_h, row5, consts1);
    tmp2_h = vmlal_high_lane_s16::<0>(tmp2_h, row3, consts2);
    tmp2_h = vmlal_high_lane_s16::<1>(tmp2_h, row1, consts2);

    // First pass, descale and narrow to 16 bits
    const DESCALE_P1: i32 = CONST_BITS - PASS1_BITS + 1;
    let row0: int16x8_t = vrshrn_high_n_s32::<DESCALE_P1>(
        vrshrn_n_s32::<DESCALE_P1>(vaddq_s32(tmp10_l, tmp2_l)),
        vaddq_s32(tmp10_h, tmp2_h),
    );
    let row3: int16x8_t = vrshrn_high_n_s32::<DESCALE_P1>(
        vrshrn_n_s32::<DESCALE_P1>(vsubq_s32(tmp10_l, tmp2_l)),
        vsubq_s32(tmp10_h, tmp2_h),
    );
    let row1: int16x8_t = vrshrn_high_n_s32::<DESCALE_P1>(
        vrshrn_n_s32::<DESCALE_P1>(vaddq_s32(tmp12_l, tmp0_l)),
        vaddq_s32(tmp12_h, tmp0_h),
    );
    let row2: int16x8_t = vrshrn_high_n_s32::<DESCALE_P1>(
        vrshrn_n_s32::<DESCALE_P1>(vsubq_s32(tmp12_l, tmp0_l)),
        vsubq_s32(tmp12_h, tmp0_h),
    );

    // Transpose 8x4 block for second pass
    let row_01: int16x8x2_t = vtrnq_s16(row0, row1);
    let row_23: int16x8x2_t = vtrnq_s16(row2, row3);

    let cols_0426: int32x4x2_t = vtrnq_s32(
        vreinterpretq_s32_s16(row_01.0),
        vreinterpretq_s32_s16(row_23.0),
    );
    let cols_1537: int32x4x2_t = vtrnq_s32(
        vreinterpretq_s32_s16(row_01.1),
        vreinterpretq_s32_s16(row_23.1),
    );

    let col0: int16x4_t = vreinterpret_s16_s32(vget_low_s32(cols_0426.0));
    let col1: int16x4_t = vreinterpret_s16_s32(vget_low_s32(cols_1537.0));
    let col2: int16x4_t = vreinterpret_s16_s32(vget_low_s32(cols_0426.1));
    let col3: int16x4_t = vreinterpret_s16_s32(vget_low_s32(cols_1537.1));
    let col5: int16x4_t = vreinterpret_s16_s32(vget_high_s32(cols_1537.0));
    let col6: int16x4_t = vreinterpret_s16_s32(vget_high_s32(cols_0426.1));
    let col7: int16x4_t = vreinterpret_s16_s32(vget_high_s32(cols_1537.1));

    // Second pass of IDCT

    // Even part
    let tmp0: int32x4_t = vshll_n_s16(col0, CONST_BITS + 1);
    let mut tmp2: int32x4_t = vmull_lane_s16(col2, consts0, 0);
    tmp2 = vmlal_lane_s16(tmp2, col6, consts0, 1);

    let tmp10: int32x4_t = vaddq_s32(tmp0, tmp2);
    let tmp12: int32x4_t = vsubq_s32(tmp0, tmp2);

    // Odd part
    let mut tmp0: int32x4_t = vmull_lane_s16(col7, consts0, 2);
    tmp0 = vmlal_lane_s16(tmp0, col5, consts0, 3);
    tmp0 = vmlal_lane_s16(tmp0, col3, consts1, 0);
    tmp0 = vmlal_lane_s16(tmp0, col1, consts1, 1);

    let mut tmp2: int32x4_t = vmull_lane_s16(col7, consts1, 2);
    tmp2 = vmlal_lane_s16(tmp2, col5, consts1, 3);
    tmp2 = vmlal_lane_s16(tmp2, col3, consts2, 0);
    tmp2 = vmlal_lane_s16(tmp2, col1, consts2, 1);

    // Final output stage: descale and clamp to [0, 255]
    // The C code uses vaddhn/vsubhn which does a narrowing shift of 16 bits,
    // then vrsraq for the remaining shift. Combined shift is:
    // CONST_BITS + PASS1_BITS + 3 + 1 = 13 + 2 + 3 + 1 = 19
    let output_cols_02: int16x8_t = vcombine_s16(vaddhn_s32(tmp10, tmp2), vsubhn_s32(tmp12, tmp0));
    let output_cols_13: int16x8_t = vcombine_s16(vaddhn_s32(tmp12, tmp0), vsubhn_s32(tmp10, tmp2));

    // Level shift and remaining descale
    let center: int16x8_t = vdupq_n_s16(CENTERJSAMPLE);
    let output_cols_02: int16x8_t = vrsraq_n_s16::<{ 13 + 2 + 3 + 1 - 16 }>(center, output_cols_02);
    let output_cols_13: int16x8_t = vrsraq_n_s16::<{ 13 + 2 + 3 + 1 - 16 }>(center, output_cols_13);

    // Narrow to 8-bit unsigned with saturation
    let u8_cols_02: uint8x8_t = vqmovun_s16(output_cols_02);
    let u8_cols_13: uint8x8_t = vqmovun_s16(output_cols_13);

    // Interleave columns and store
    let interleaved: uint8x8x2_t = vzip_u8(u8_cols_02, u8_cols_13);
    let output_01_23: uint16x4x2_t = uint16x4x2_t(
        vreinterpret_u16_u8(interleaved.0),
        vreinterpret_u16_u8(interleaved.1),
    );

    // Store 4x4 block row by row
    vst2_lane_u16::<0>(output as *mut u16, output_01_23);
    vst2_lane_u16::<1>(output.add(stride) as *mut u16, output_01_23);
    vst2_lane_u16::<2>(output.add(2 * stride) as *mut u16, output_01_23);
    vst2_lane_u16::<3>(output.add(3 * stride) as *mut u16, output_01_23);
}

/// 2x2 IDCT for 1/4 scale decode, rows `stride` bytes apart.
///
/// Closely follows `jsimd_idct_2x2_neon` from libjpeg-turbo.
///
/// # Safety
/// `output` must point to at least `stride + 2` writable bytes. NEON is
/// mandatory on aarch64.
#[target_feature(enable = "neon")]
#[inline]
pub(crate) unsafe fn neon_idct_2x2_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    output: *mut u8,
    stride: usize,
) {
    let cptr: *const i16 = coeffs.as_ptr();
    let qptr: *const i16 = quant.as_ptr() as *const i16;
    // Load DCT coefficients (rows 0, 1, 3, 5, 7)
    let row0: int16x8_t = vld1q_s16(cptr);
    let row1: int16x8_t = vld1q_s16(cptr.add(8));
    let row3: int16x8_t = vld1q_s16(cptr.add(24));
    let row5: int16x8_t = vld1q_s16(cptr.add(40));
    let row7: int16x8_t = vld1q_s16(cptr.add(56));

    // Load quantization table values
    let quant_row0: int16x8_t = vld1q_s16(qptr);
    let quant_row1: int16x8_t = vld1q_s16(qptr.add(8));
    let quant_row3: int16x8_t = vld1q_s16(qptr.add(24));
    let quant_row5: int16x8_t = vld1q_s16(qptr.add(40));
    let quant_row7: int16x8_t = vld1q_s16(qptr.add(56));

    // Dequantize DCT coefficients
    let row0: int16x8_t = vmulq_s16(row0, quant_row0);
    let row1: int16x8_t = vmulq_s16(row1, quant_row1);
    let row3: int16x8_t = vmulq_s16(row3, quant_row3);
    let row5: int16x8_t = vmulq_s16(row5, quant_row5);
    let row7: int16x8_t = vmulq_s16(row7, quant_row7);

    // Load IDCT conversion constants
    let consts: int16x4_t = vld1_s16(IDCT_2X2_CONSTS.data.as_ptr());

    // Pass 1: process columns

    // Even part
    let tmp10_l: int32x4_t = vshll_n_s16(vget_low_s16(row0), CONST_BITS + 2);
    let tmp10_h: int32x4_t = vshll_n_s16(vget_high_s16(row0), CONST_BITS + 2);

    // Odd part
    let mut tmp0_l: int32x4_t = vmull_lane_s16(vget_low_s16(row1), consts, 3);
    tmp0_l = vmlal_lane_s16(tmp0_l, vget_low_s16(row3), consts, 2);
    tmp0_l = vmlal_lane_s16(tmp0_l, vget_low_s16(row5), consts, 1);
    tmp0_l = vmlal_lane_s16(tmp0_l, vget_low_s16(row7), consts, 0);
    let mut tmp0_h: int32x4_t = vmull_lane_s16(vget_high_s16(row1), consts, 3);
    tmp0_h = vmlal_lane_s16(tmp0_h, vget_high_s16(row3), consts, 2);
    tmp0_h = vmlal_lane_s16(tmp0_h, vget_high_s16(row5), consts, 1);
    tmp0_h = vmlal_lane_s16(tmp0_h, vget_high_s16(row7), consts, 0);

    // Final output stage: descale and narrow to 16-bit
    // Descale by CONST_BITS (13)
    let row0: int16x8_t = vcombine_s16(
        vrshrn_n_s32::<13>(vaddq_s32(tmp10_l, tmp0_l)),
        vrshrn_n_s32::<13>(vaddq_s32(tmp10_h, tmp0_h)),
    );
    let row1: int16x8_t = vcombine_s16(
        vrshrn_n_s32::<13>(vsubq_s32(tmp10_l, tmp0_l)),
        vrshrn_n_s32::<13>(vsubq_s32(tmp10_h, tmp0_h)),
    );

    // Transpose two rows for second pass
    let cols_0246_1357: int16x8x2_t = vtrnq_s16(row0, row1);
    let cols_0246: int16x8_t = cols_0246_1357.0;
    let cols_1357: int16x8_t = cols_0246_1357.1;

    // Duplicate columns so each is accessible in its own vector
    let cols_1155_3377: int32x4x2_t = vtrnq_s32(
        vreinterpretq_s32_s16(cols_1357),
        vreinterpretq_s32_s16(cols_1357),
    );
    let cols_1155: int16x8_t = vreinterpretq_s16_s32(cols_1155_3377.0);
    let cols_3377: int16x8_t = vreinterpretq_s16_s32(cols_1155_3377.1);

    // Pass 2: process two rows

    // Even part: only col0 matters
    let tmp10: int32x4_t = vshll_n_s16(vget_low_s16(cols_0246), CONST_BITS + 2);

    // Odd part
    let mut tmp0: int32x4_t = vmull_lane_s16(vget_low_s16(cols_1155), consts, 3);
    tmp0 = vmlal_lane_s16(tmp0, vget_low_s16(cols_3377), consts, 2);
    tmp0 = vmlal_lane_s16(tmp0, vget_high_s16(cols_1155), consts, 1);
    tmp0 = vmlal_lane_s16(tmp0, vget_high_s16(cols_3377), consts, 0);

    // Final output stage: descale and clamp to [0, 255]
    // C code uses vaddhn (shift 16) then vrsraq for remaining bits
    let output_s16: int16x8_t = vcombine_s16(vaddhn_s32(tmp10, tmp0), vsubhn_s32(tmp10, tmp0));
    let center: int16x8_t = vdupq_n_s16(CENTERJSAMPLE);
    // Remaining shift: CONST_BITS + PASS1_BITS + 3 + 2 - 16 = 13 + 2 + 3 + 2 - 16 = 4
    let output_s16: int16x8_t = vrsraq_n_s16::<{ 13 + 2 + 3 + 2 - 16 }>(center, output_s16);
    let output_u8: uint8x8_t = vqmovun_s16(output_s16);

    // Store 2x2 block
    // The output layout from the C code stores as:
    // output[0][0] = lane 0, output[1][0] = lane 1
    // output[0][1] = lane 4, output[1][1] = lane 5
    vst1_lane_u8::<0>(output, output_u8);
    vst1_lane_u8::<4>(output.add(1), output_u8);
    vst1_lane_u8::<1>(output.add(stride), output_u8);
    vst1_lane_u8::<5>(output.add(stride + 1), output_u8);
}

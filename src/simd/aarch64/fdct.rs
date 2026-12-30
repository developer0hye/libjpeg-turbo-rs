//! NEON forward DCTs of one 8x8 block, from registers to registers.
//!
//! [`neon_fdct_islow`] is libjpeg-turbo's `jfdctint-neon.c` (accurate integer,
//! after Loeffler, Ligtenberg and Moschytz), [`neon_fdct_ifast`] its
//! `jfdctfst-neon.c` (fast integer, after Arai, Agui and Nakajima). Both take
//! columns of samples less 128 and return rows of coefficients, bit for bit
//! those of `fdct_islow` and `fdct_ifast_raw`: the first are 8 times those of
//! the true DCT, the second carry the scale factors of that algorithm as well.
//! The divisors of the quantizer take the factors away.

use core::arch::aarch64::*;

/// A register for each row, or for each column, of a block.
pub(super) type Rows = [int16x8_t; 8];

const CONST_BITS: i32 = 13;
const PASS1_BITS: i32 = 2;
const DESCALE_P1: i32 = CONST_BITS - PASS1_BITS;
const DESCALE_P2: i32 = CONST_BITS + PASS1_BITS;

// Constants packed for lane-indexed multiply, matching libjpeg-turbo layout.
// consts[0]: F_0_298, -F_0_390,  F_0_541,  F_0_765
// consts[1]: -F_0_899,  F_1_175,  F_1_501, -F_1_847
// consts[2]: -F_1_961,  F_2_053, -F_2_562,  F_3_072
#[repr(align(16))]
struct FdctConsts {
    data: [i16; 12],
}

const FDCT_CONSTS: FdctConsts = FdctConsts {
    data: [
        2446, -3196, 4433, 6270, // F_0_298, -F_0_390, F_0_541, F_0_765
        -7373, 9633, 12299, -15137, // -F_0_899, F_1_175, F_1_501, -F_1_847
        -16069, 16819, -20995, 25172, // -F_1_961, F_2_053, -F_2_562, F_3_072
    ],
};

/// Rows to columns and back.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn transpose(r: Rows) -> Rows {
    #[inline]
    #[target_feature(enable = "neon")]
    fn pairs(a: int16x8_t, b: int16x8_t) -> (int32x4_t, int32x4_t) {
        let int16x8x2_t(even, odd) = vtrnq_s16(a, b);
        (vreinterpretq_s32_s16(even), vreinterpretq_s32_s16(odd))
    }
    let ((a0, a1), (b0, b1)) = (pairs(r[0], r[1]), pairs(r[2], r[3]));
    let ((c0, c1), (d0, d1)) = (pairs(r[4], r[5]), pairs(r[6], r[7]));
    let (ac0, ac1) = (vtrnq_s32(a0, c0), vtrnq_s32(a1, c1));
    let (bd0, bd1) = (vtrnq_s32(b0, d0), vtrnq_s32(b1, d1));
    let (c04, c15) = (vzipq_s32(ac0.0, bd0.0), vzipq_s32(ac1.0, bd1.0));
    let (c26, c37) = (vzipq_s32(ac0.1, bd0.1), vzipq_s32(ac1.1, bd1.1));
    [c04.0, c15.0, c26.0, c37.0, c04.1, c15.1, c26.1, c37.1].map(|c| vreinterpretq_s16_s32(c))
}

/// The fast transform. Its two passes are the same.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn neon_fdct_ifast(columns: Rows) -> Rows {
    fast_pass(transpose(fast_pass(columns)))
}

#[inline]
#[target_feature(enable = "neon")]
fn fast_pass(d: Rows) -> Rows {
    // 98, 139, 181 and 334 - 256, times 128. The instruction doubles the
    // product and drops 16 bits, so the result is the product of the integer
    // constant shifted right by 8, as in the scalar kernel.
    const TIMES_98: i16 = 98 * 128;
    const TIMES_139: i16 = 139 * 128;
    const TIMES_181: i16 = 181 * 128;
    const TIMES_78: i16 = (334 - 256) * 128;

    let (s0, d0) = (vaddq_s16(d[0], d[7]), vsubq_s16(d[0], d[7]));
    let (s1, d1) = (vaddq_s16(d[1], d[6]), vsubq_s16(d[1], d[6]));
    let (s2, d2) = (vaddq_s16(d[2], d[5]), vsubq_s16(d[2], d[5]));
    let (s3, d3) = (vaddq_s16(d[3], d[4]), vsubq_s16(d[3], d[4]));

    let (even, odd) = (vaddq_s16(s0, s3), vaddq_s16(s1, s2));
    let (t12, t13) = (vsubq_s16(s1, s2), vsubq_s16(s0, s3));
    let z1: int16x8_t = vqdmulhq_n_s16(vaddq_s16(t12, t13), TIMES_181);

    let t10: int16x8_t = vaddq_s16(d3, d2);
    let t11: int16x8_t = vaddq_s16(d2, d1);
    let t12: int16x8_t = vaddq_s16(d1, d0);
    let z5: int16x8_t = vqdmulhq_n_s16(vsubq_s16(t10, t12), TIMES_98);
    let z2: int16x8_t = vaddq_s16(vqdmulhq_n_s16(t10, TIMES_139), z5);
    let z4: int16x8_t = vaddq_s16(vqdmulhq_n_s16(t12, TIMES_78), vaddq_s16(t12, z5));
    let z3: int16x8_t = vqdmulhq_n_s16(t11, TIMES_181);
    let (z11, z13) = (vaddq_s16(d0, z3), vsubq_s16(d0, z3));

    [
        vaddq_s16(even, odd),
        vaddq_s16(z11, z4),
        vaddq_s16(t13, z1),
        vsubq_s16(z13, z2),
        vsubq_s16(even, odd),
        vaddq_s16(z13, z2),
        vsubq_s16(t13, z1),
        vsubq_s16(z11, z4),
    ]
}

/// The accurate transform.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn neon_fdct_islow(columns: Rows) -> Rows {
    let [col0_in, col1_in, col2_in, col3_in, col4_in, col5_in, col6_in, col7_in] = columns;

    // Load constants
    // SAFETY: the array holds the 12 words that are read.
    let (consts0, consts1, consts2): (int16x4_t, int16x4_t, int16x4_t) = unsafe {
        let data: *const i16 = FDCT_CONSTS.data.as_ptr();
        (vld1_s16(data), vld1_s16(data.add(4)), vld1_s16(data.add(8)))
    };

    // ------ Pass 1: process rows (columns are already transposed) ------

    let tmp0: int16x8_t = vaddq_s16(col0_in, col7_in);
    let tmp7: int16x8_t = vsubq_s16(col0_in, col7_in);
    let tmp1: int16x8_t = vaddq_s16(col1_in, col6_in);
    let tmp6: int16x8_t = vsubq_s16(col1_in, col6_in);
    let tmp2: int16x8_t = vaddq_s16(col2_in, col5_in);
    let tmp5: int16x8_t = vsubq_s16(col2_in, col5_in);
    let tmp3: int16x8_t = vaddq_s16(col3_in, col4_in);
    let tmp4: int16x8_t = vsubq_s16(col3_in, col4_in);

    // Even part
    let tmp10: int16x8_t = vaddq_s16(tmp0, tmp3);
    let tmp13: int16x8_t = vsubq_s16(tmp0, tmp3);
    let tmp11: int16x8_t = vaddq_s16(tmp1, tmp2);
    let tmp12: int16x8_t = vsubq_s16(tmp1, tmp2);

    let col0: int16x8_t = vshlq_n_s16(vaddq_s16(tmp10, tmp11), PASS1_BITS as _);
    let col4: int16x8_t = vshlq_n_s16(vsubq_s16(tmp10, tmp11), PASS1_BITS as _);

    let tmp12_add_tmp13: int16x8_t = vaddq_s16(tmp12, tmp13);
    let z1_l: int32x4_t = vmull_lane_s16(vget_low_s16(tmp12_add_tmp13), consts0, 2);
    let z1_h: int32x4_t = vmull_lane_s16(vget_high_s16(tmp12_add_tmp13), consts0, 2);

    let col2_l: int32x4_t = vmlal_lane_s16(z1_l, vget_low_s16(tmp13), consts0, 3);
    let col2_h: int32x4_t = vmlal_lane_s16(z1_h, vget_high_s16(tmp13), consts0, 3);
    let col2: int16x8_t = vcombine_s16(
        vrshrn_n_s32(col2_l, DESCALE_P1 as _),
        vrshrn_n_s32(col2_h, DESCALE_P1 as _),
    );

    let col6_l: int32x4_t = vmlal_lane_s16(z1_l, vget_low_s16(tmp12), consts1, 3);
    let col6_h: int32x4_t = vmlal_lane_s16(z1_h, vget_high_s16(tmp12), consts1, 3);
    let col6: int16x8_t = vcombine_s16(
        vrshrn_n_s32(col6_l, DESCALE_P1 as _),
        vrshrn_n_s32(col6_h, DESCALE_P1 as _),
    );

    // Odd part
    let z1: int16x8_t = vaddq_s16(tmp4, tmp7);
    let z2: int16x8_t = vaddq_s16(tmp5, tmp6);
    let z3: int16x8_t = vaddq_s16(tmp4, tmp6);
    let z4: int16x8_t = vaddq_s16(tmp5, tmp7);

    let mut z5_l: int32x4_t = vmull_lane_s16(vget_low_s16(z3), consts1, 1);
    let mut z5_h: int32x4_t = vmull_lane_s16(vget_high_s16(z3), consts1, 1);
    z5_l = vmlal_lane_s16(z5_l, vget_low_s16(z4), consts1, 1);
    z5_h = vmlal_lane_s16(z5_h, vget_high_s16(z4), consts1, 1);

    let mut tmp4_l: int32x4_t = vmull_lane_s16(vget_low_s16(tmp4), consts0, 0);
    let mut tmp4_h: int32x4_t = vmull_lane_s16(vget_high_s16(tmp4), consts0, 0);
    let mut tmp5_l: int32x4_t = vmull_lane_s16(vget_low_s16(tmp5), consts2, 1);
    let mut tmp5_h: int32x4_t = vmull_lane_s16(vget_high_s16(tmp5), consts2, 1);
    let mut tmp6_l: int32x4_t = vmull_lane_s16(vget_low_s16(tmp6), consts2, 3);
    let mut tmp6_h: int32x4_t = vmull_lane_s16(vget_high_s16(tmp6), consts2, 3);
    let mut tmp7_l: int32x4_t = vmull_lane_s16(vget_low_s16(tmp7), consts1, 2);
    let mut tmp7_h: int32x4_t = vmull_lane_s16(vget_high_s16(tmp7), consts1, 2);

    let z1_l: int32x4_t = vmull_lane_s16(vget_low_s16(z1), consts1, 0);
    let z1_h: int32x4_t = vmull_lane_s16(vget_high_s16(z1), consts1, 0);
    let z2_l: int32x4_t = vmull_lane_s16(vget_low_s16(z2), consts2, 2);
    let z2_h: int32x4_t = vmull_lane_s16(vget_high_s16(z2), consts2, 2);
    let mut z3_l: int32x4_t = vmull_lane_s16(vget_low_s16(z3), consts2, 0);
    let mut z3_h: int32x4_t = vmull_lane_s16(vget_high_s16(z3), consts2, 0);
    let mut z4_l: int32x4_t = vmull_lane_s16(vget_low_s16(z4), consts0, 1);
    let mut z4_h: int32x4_t = vmull_lane_s16(vget_high_s16(z4), consts0, 1);

    z3_l = vaddq_s32(z3_l, z5_l);
    z3_h = vaddq_s32(z3_h, z5_h);
    z4_l = vaddq_s32(z4_l, z5_l);
    z4_h = vaddq_s32(z4_h, z5_h);

    tmp4_l = vaddq_s32(tmp4_l, z1_l);
    tmp4_h = vaddq_s32(tmp4_h, z1_h);
    tmp4_l = vaddq_s32(tmp4_l, z3_l);
    tmp4_h = vaddq_s32(tmp4_h, z3_h);
    let col7: int16x8_t = vcombine_s16(
        vrshrn_n_s32(tmp4_l, DESCALE_P1 as _),
        vrshrn_n_s32(tmp4_h, DESCALE_P1 as _),
    );

    tmp5_l = vaddq_s32(tmp5_l, z2_l);
    tmp5_h = vaddq_s32(tmp5_h, z2_h);
    tmp5_l = vaddq_s32(tmp5_l, z4_l);
    tmp5_h = vaddq_s32(tmp5_h, z4_h);
    let col5: int16x8_t = vcombine_s16(
        vrshrn_n_s32(tmp5_l, DESCALE_P1 as _),
        vrshrn_n_s32(tmp5_h, DESCALE_P1 as _),
    );

    tmp6_l = vaddq_s32(tmp6_l, z2_l);
    tmp6_h = vaddq_s32(tmp6_h, z2_h);
    tmp6_l = vaddq_s32(tmp6_l, z3_l);
    tmp6_h = vaddq_s32(tmp6_h, z3_h);
    let col3: int16x8_t = vcombine_s16(
        vrshrn_n_s32(tmp6_l, DESCALE_P1 as _),
        vrshrn_n_s32(tmp6_h, DESCALE_P1 as _),
    );

    tmp7_l = vaddq_s32(tmp7_l, z1_l);
    tmp7_h = vaddq_s32(tmp7_h, z1_h);
    tmp7_l = vaddq_s32(tmp7_l, z4_l);
    tmp7_h = vaddq_s32(tmp7_h, z4_h);
    let col1: int16x8_t = vcombine_s16(
        vrshrn_n_s32(tmp7_l, DESCALE_P1 as _),
        vrshrn_n_s32(tmp7_h, DESCALE_P1 as _),
    );

    let [row0, row1, row2, row3, row4, row5, row6, row7] =
        transpose([col0, col1, col2, col3, col4, col5, col6, col7]);

    // ------ Pass 2: process columns ------

    let tmp0: int16x8_t = vaddq_s16(row0, row7);
    let tmp7: int16x8_t = vsubq_s16(row0, row7);
    let tmp1: int16x8_t = vaddq_s16(row1, row6);
    let tmp6: int16x8_t = vsubq_s16(row1, row6);
    let tmp2: int16x8_t = vaddq_s16(row2, row5);
    let tmp5: int16x8_t = vsubq_s16(row2, row5);
    let tmp3: int16x8_t = vaddq_s16(row3, row4);
    let tmp4: int16x8_t = vsubq_s16(row3, row4);

    let tmp10: int16x8_t = vaddq_s16(tmp0, tmp3);
    let tmp13: int16x8_t = vsubq_s16(tmp0, tmp3);
    let tmp11: int16x8_t = vaddq_s16(tmp1, tmp2);
    let tmp12: int16x8_t = vsubq_s16(tmp1, tmp2);

    let out_row0: int16x8_t = vrshrq_n_s16(vaddq_s16(tmp10, tmp11), PASS1_BITS as _);
    let out_row4: int16x8_t = vrshrq_n_s16(vsubq_s16(tmp10, tmp11), PASS1_BITS as _);

    let tmp12_add_tmp13: int16x8_t = vaddq_s16(tmp12, tmp13);
    let z1_l: int32x4_t = vmull_lane_s16(vget_low_s16(tmp12_add_tmp13), consts0, 2);
    let z1_h: int32x4_t = vmull_lane_s16(vget_high_s16(tmp12_add_tmp13), consts0, 2);

    let row2_l: int32x4_t = vmlal_lane_s16(z1_l, vget_low_s16(tmp13), consts0, 3);
    let row2_h: int32x4_t = vmlal_lane_s16(z1_h, vget_high_s16(tmp13), consts0, 3);
    let out_row2: int16x8_t = vcombine_s16(
        vrshrn_n_s32(row2_l, DESCALE_P2 as _),
        vrshrn_n_s32(row2_h, DESCALE_P2 as _),
    );

    let row6_l: int32x4_t = vmlal_lane_s16(z1_l, vget_low_s16(tmp12), consts1, 3);
    let row6_h: int32x4_t = vmlal_lane_s16(z1_h, vget_high_s16(tmp12), consts1, 3);
    let out_row6: int16x8_t = vcombine_s16(
        vrshrn_n_s32(row6_l, DESCALE_P2 as _),
        vrshrn_n_s32(row6_h, DESCALE_P2 as _),
    );

    let z1: int16x8_t = vaddq_s16(tmp4, tmp7);
    let z2: int16x8_t = vaddq_s16(tmp5, tmp6);
    let z3: int16x8_t = vaddq_s16(tmp4, tmp6);
    let z4: int16x8_t = vaddq_s16(tmp5, tmp7);

    let mut z5_l: int32x4_t = vmull_lane_s16(vget_low_s16(z3), consts1, 1);
    let mut z5_h: int32x4_t = vmull_lane_s16(vget_high_s16(z3), consts1, 1);
    z5_l = vmlal_lane_s16(z5_l, vget_low_s16(z4), consts1, 1);
    z5_h = vmlal_lane_s16(z5_h, vget_high_s16(z4), consts1, 1);

    let mut tmp4_l: int32x4_t = vmull_lane_s16(vget_low_s16(tmp4), consts0, 0);
    let mut tmp4_h: int32x4_t = vmull_lane_s16(vget_high_s16(tmp4), consts0, 0);
    let mut tmp5_l: int32x4_t = vmull_lane_s16(vget_low_s16(tmp5), consts2, 1);
    let mut tmp5_h: int32x4_t = vmull_lane_s16(vget_high_s16(tmp5), consts2, 1);
    let mut tmp6_l: int32x4_t = vmull_lane_s16(vget_low_s16(tmp6), consts2, 3);
    let mut tmp6_h: int32x4_t = vmull_lane_s16(vget_high_s16(tmp6), consts2, 3);
    let mut tmp7_l: int32x4_t = vmull_lane_s16(vget_low_s16(tmp7), consts1, 2);
    let mut tmp7_h: int32x4_t = vmull_lane_s16(vget_high_s16(tmp7), consts1, 2);

    let z1_l: int32x4_t = vmull_lane_s16(vget_low_s16(z1), consts1, 0);
    let z1_h: int32x4_t = vmull_lane_s16(vget_high_s16(z1), consts1, 0);
    let z2_l: int32x4_t = vmull_lane_s16(vget_low_s16(z2), consts2, 2);
    let z2_h: int32x4_t = vmull_lane_s16(vget_high_s16(z2), consts2, 2);
    let mut z3_l: int32x4_t = vmull_lane_s16(vget_low_s16(z3), consts2, 0);
    let mut z3_h: int32x4_t = vmull_lane_s16(vget_high_s16(z3), consts2, 0);
    let mut z4_l: int32x4_t = vmull_lane_s16(vget_low_s16(z4), consts0, 1);
    let mut z4_h: int32x4_t = vmull_lane_s16(vget_high_s16(z4), consts0, 1);

    z3_l = vaddq_s32(z3_l, z5_l);
    z3_h = vaddq_s32(z3_h, z5_h);
    z4_l = vaddq_s32(z4_l, z5_l);
    z4_h = vaddq_s32(z4_h, z5_h);

    tmp4_l = vaddq_s32(tmp4_l, z1_l);
    tmp4_h = vaddq_s32(tmp4_h, z1_h);
    tmp4_l = vaddq_s32(tmp4_l, z3_l);
    tmp4_h = vaddq_s32(tmp4_h, z3_h);
    let out_row7: int16x8_t = vcombine_s16(
        vrshrn_n_s32(tmp4_l, DESCALE_P2 as _),
        vrshrn_n_s32(tmp4_h, DESCALE_P2 as _),
    );

    tmp5_l = vaddq_s32(tmp5_l, z2_l);
    tmp5_h = vaddq_s32(tmp5_h, z2_h);
    tmp5_l = vaddq_s32(tmp5_l, z4_l);
    tmp5_h = vaddq_s32(tmp5_h, z4_h);
    let out_row5: int16x8_t = vcombine_s16(
        vrshrn_n_s32(tmp5_l, DESCALE_P2 as _),
        vrshrn_n_s32(tmp5_h, DESCALE_P2 as _),
    );

    tmp6_l = vaddq_s32(tmp6_l, z2_l);
    tmp6_h = vaddq_s32(tmp6_h, z2_h);
    tmp6_l = vaddq_s32(tmp6_l, z3_l);
    tmp6_h = vaddq_s32(tmp6_h, z3_h);
    let out_row3: int16x8_t = vcombine_s16(
        vrshrn_n_s32(tmp6_l, DESCALE_P2 as _),
        vrshrn_n_s32(tmp6_h, DESCALE_P2 as _),
    );

    tmp7_l = vaddq_s32(tmp7_l, z1_l);
    tmp7_h = vaddq_s32(tmp7_h, z1_h);
    tmp7_l = vaddq_s32(tmp7_l, z4_l);
    tmp7_h = vaddq_s32(tmp7_h, z4_h);
    let out_row1: int16x8_t = vcombine_s16(
        vrshrn_n_s32(tmp7_l, DESCALE_P2 as _),
        vrshrn_n_s32(tmp7_h, DESCALE_P2 as _),
    );

    [
        out_row0, out_row1, out_row2, out_row3, out_row4, out_row5, out_row6, out_row7,
    ]
}

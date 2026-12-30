//! The fast inverse DCT (`DctMethod::IsFast`) in 16 bits, eight columns or rows
//! at a time.
//!
//! The arithmetic is that of libjpeg-turbo's `jidctfst-neon.c`. Where the values
//! of a block do not fit into 16 bits, the same sums wrap, so the samples are the
//! same for every input. New is the shorter way for blocks whose coefficients lie
//! in the first four rows and columns.

use core::arch::aarch64::*;

use crate::decode::idct::AANSCALES;

/// The constants of `jidctfst.c` without their whole part, times 2^15:
/// 277, 362, 473 and 669 over 256.
const F_0_082: i16 = (277 - 256) << 7;
const F_0_414: i16 = (362 - 256) << 7;
const F_0_847: i16 = (473 - 256) << 7;
const F_0_613: i16 = (669 - 2 * 256) << 7;

/// The first pass leaves two fractional bits, and the whole transform a factor
/// of 8.
const FINAL_SHIFT: i32 = 5;

/// `x` times 1 and a fraction, rounded down.
macro_rules! times_1 {
    ($x:expr, $fraction:expr) => {{
        let x: int16x8_t = $x;
        vaddq_s16(vqdmulhq_n_s16(x, $fraction), x)
    }};
}

/// What the even and the odd half of a pass give, put together.
macro_rules! both_halves {
    ([$e0:expr, $e1:expr, $e2:expr, $e3:expr], [$o4:expr, $o5:expr, $o6:expr, $o7:expr]) => {
        [
            vaddq_s16($e0, $o7),
            vaddq_s16($e1, $o6),
            vaddq_s16($e2, $o5),
            vsubq_s16($e3, $o4),
            vaddq_s16($e3, $o4),
            vsubq_s16($e2, $o5),
            vsubq_s16($e1, $o6),
            vsubq_s16($e0, $o7),
        ]
    };
}

/// The odd half of a pass from the sums and differences of its inputs, with the
/// names of `jidctfst-neon.c`.
macro_rules! odd_half {
    ($z13:expr, $neg_z10:expr, $z11:expr, $z12:expr) => {{
        let (z13, neg_z10, z11, z12) = ($z13, $neg_z10, $z11, $z12);
        let o7: int16x8_t = vaddq_s16(z11, z13);
        let tmp11: int16x8_t = times_1!(vsubq_s16(z11, z13), F_0_414);
        let z5: int16x8_t = times_1!(vsubq_s16(z12, neg_z10), F_0_847);
        let tmp10: int16x8_t = vsubq_s16(times_1!(z12, F_0_082), z5);
        let twice: int16x8_t = vaddq_s16(neg_z10, neg_z10);
        let tmp12: int16x8_t = vaddq_s16(vqdmulhq_n_s16(neg_z10, F_0_613), twice);
        let o6: int16x8_t = vsubq_s16(vaddq_s16(tmp12, z5), o7);
        let o5: int16x8_t = vsubq_s16(tmp11, o6);
        let o4: int16x8_t = vaddq_s16(tmp10, o5);
        (o4, o5, o6, o7)
    }};
}

/// One pass (figure 4-8 in Pennebaker and Mitchell's book).
macro_rules! pass {
    ($rows:expr) => {{
        let [s0, s1, s2, s3, s4, s5, s6, s7]: [int16x8_t; 8] = $rows;
        let (tmp10, tmp11) = (vaddq_s16(s0, s4), vsubq_s16(s0, s4));
        let tmp13: int16x8_t = vaddq_s16(s2, s6);
        let tmp12: int16x8_t = vsubq_s16(times_1!(vsubq_s16(s2, s6), F_0_414), tmp13);
        let (e0, e3) = (vaddq_s16(tmp10, tmp13), vsubq_s16(tmp10, tmp13));
        let (e1, e2) = (vaddq_s16(tmp11, tmp12), vsubq_s16(tmp11, tmp12));
        let (o4, o5, o6, o7) = odd_half!(
            vaddq_s16(s5, s3),
            vsubq_s16(s3, s5),
            vaddq_s16(s1, s7),
            vsubq_s16(s1, s7)
        );
        both_halves!([e0, e1, e2, e3], [o4, o5, o6, o7])
    }};
}

/// [`pass!`] without its last four inputs, which are 0.
macro_rules! pass_of_four {
    ($rows:expr) => {{
        let [s0, s1, s2, s3]: [int16x8_t; 4] = $rows;
        // 1.414 times `s2` without `s2`.
        let tmp12: int16x8_t = vqdmulhq_n_s16(s2, F_0_414);
        let (e0, e3) = (vaddq_s16(s0, s2), vsubq_s16(s0, s2));
        let (e1, e2) = (vaddq_s16(s0, tmp12), vsubq_s16(s0, tmp12));
        let (o4, o5, o6, o7) = odd_half!(s3, s3, s1, s1);
        both_halves!([e0, e1, e2, e3], [o4, o5, o6, o7])
    }};
}

macro_rules! words {
    ($zip:ident, $a:expr, $b:expr) => {
        vreinterpretq_s32_s16($zip($a, $b))
    };
}
macro_rules! dwords {
    ($zip:ident, $a:expr, $b:expr) => {
        vreinterpretq_s64_s32($zip($a, $b))
    };
}

/// Columns become rows.
macro_rules! transpose {
    ($rows:expr) => {{
        let [r0, r1, r2, r3, r4, r5, r6, r7]: [int16x8_t; 8] = $rows;
        let (a0, a4) = (words!(vzip1q_s16, r0, r1), words!(vzip2q_s16, r0, r1));
        let (a1, a5) = (words!(vzip1q_s16, r2, r3), words!(vzip2q_s16, r2, r3));
        let (a2, a6) = (words!(vzip1q_s16, r4, r5), words!(vzip2q_s16, r4, r5));
        let (a3, a7) = (words!(vzip1q_s16, r6, r7), words!(vzip2q_s16, r6, r7));
        let (b0, b1) = (dwords!(vzip1q_s32, a0, a1), dwords!(vzip2q_s32, a0, a1));
        let (b2, b3) = (dwords!(vzip1q_s32, a2, a3), dwords!(vzip2q_s32, a2, a3));
        let (b4, b5) = (dwords!(vzip1q_s32, a4, a5), dwords!(vzip2q_s32, a4, a5));
        let (b6, b7) = (dwords!(vzip1q_s32, a6, a7), dwords!(vzip2q_s32, a6, a7));
        [
            vreinterpretq_s16_s64(vzip1q_s64(b0, b2)),
            vreinterpretq_s16_s64(vzip2q_s64(b0, b2)),
            vreinterpretq_s16_s64(vzip1q_s64(b1, b3)),
            vreinterpretq_s16_s64(vzip2q_s64(b1, b3)),
            vreinterpretq_s16_s64(vzip1q_s64(b4, b6)),
            vreinterpretq_s16_s64(vzip2q_s64(b4, b6)),
            vreinterpretq_s16_s64(vzip1q_s64(b5, b7)),
            vreinterpretq_s16_s64(vzip2q_s64(b5, b7)),
        ]
    }};
}

/// [`transpose!`] for rows whose last four words are 0, without the last four
/// rows of its result.
macro_rules! transpose_four {
    ($rows:expr) => {{
        let [r0, r1, r2, r3, r4, r5, r6, r7]: [int16x8_t; 8] = $rows;
        let (a0, a1) = (words!(vzip1q_s16, r0, r1), words!(vzip1q_s16, r2, r3));
        let (a2, a3) = (words!(vzip1q_s16, r4, r5), words!(vzip1q_s16, r6, r7));
        let (b0, b1) = (dwords!(vzip1q_s32, a0, a1), dwords!(vzip2q_s32, a0, a1));
        let (b2, b3) = (dwords!(vzip1q_s32, a2, a3), dwords!(vzip2q_s32, a2, a3));
        [
            vreinterpretq_s16_s64(vzip1q_s64(b0, b2)),
            vreinterpretq_s16_s64(vzip2q_s64(b0, b2)),
            vreinterpretq_s16_s64(vzip1q_s64(b1, b3)),
            vreinterpretq_s16_s64(vzip2q_s64(b1, b3)),
        ]
    }};
}

/// The samples of the columns, two rows of them in each register.
macro_rules! samples {
    ($columns:expr) => {{
        let [c0, c1, c2, c3, c4, c5, c6, c7]: [int16x8_t; 8] = $columns;
        // Column `a` in the lower half, `b` in the upper one.
        macro_rules! narrow {
            ($a:expr, $b:expr) => {{
                let a: int8x8_t = vqshrn_n_s16::<FINAL_SHIFT>($a);
                let both: int8x16_t = vqshrn_high_n_s16::<FINAL_SHIFT>(a, $b);
                veorq_u8(vreinterpretq_u8_s8(both), vdupq_n_u8(0x80))
            }};
        }
        let (a, b) = (narrow!(c0, c4), narrow!(c1, c5));
        let (c, d) = (narrow!(c2, c6), narrow!(c3, c7));
        let ab: uint16x8_t = vreinterpretq_u16_u8(vzip1q_u8(a, b));
        let ef: uint16x8_t = vreinterpretq_u16_u8(vzip2q_u8(a, b));
        let cd: uint16x8_t = vreinterpretq_u16_u8(vzip1q_u8(c, d));
        let gh: uint16x8_t = vreinterpretq_u16_u8(vzip2q_u8(c, d));
        let (l0, l1) = (vzip1q_u16(ab, cd), vzip2q_u16(ab, cd));
        let (h0, h1) = (vzip1q_u16(ef, gh), vzip2q_u16(ef, gh));
        let (l0, l1) = (vreinterpretq_u32_u16(l0), vreinterpretq_u32_u16(l1));
        let (h0, h1) = (vreinterpretq_u32_u16(h0), vreinterpretq_u32_u16(h1));
        [
            vreinterpretq_u64_u32(vzip1q_u32(l0, h0)),
            vreinterpretq_u64_u32(vzip2q_u32(l0, h0)),
            vreinterpretq_u64_u32(vzip1q_u32(l1, h1)),
            vreinterpretq_u64_u32(vzip2q_u32(l1, h1)),
        ]
    }};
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
    // SAFETY: every AArch64 processor that this module is built for has NEON.
    let rows: [uint64x2_t; 4] = unsafe { transform(coeffs, quant) };
    for (index, rows) in rows.into_iter().enumerate() {
        // SAFETY: two of the eight rows of 8 bytes that the caller vouches for.
        unsafe {
            let row: *mut u8 = output.add(2 * index * stride);
            vst1_u8(row, vreinterpret_u8_u64(vget_low_u64(rows)));
            // (`vst1q_lane_u64` wants an address that is a multiple of 8.)
            vst1_u8(row.add(stride), vreinterpret_u8_u64(vget_high_u64(rows)));
        }
    }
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

/// The samples of a block, two rows of them in each register.
#[inline]
#[target_feature(enable = "neon")]
fn transform(coeffs: &[i16; 64], quant: &[u16; 64]) -> [uint64x2_t; 4] {
    macro_rules! dequantized {
        ($coeffs:expr, $row:literal) => {{
            let (steps, scales) = (steps::<$row>(quant), steps::<$row>(&SCALES));
            // Rounded to 2^2, of which 16 bits count, as in `jddctmgr.c`.
            let low: uint16x4_t =
                vrshrn_n_u32::<12>(vmull_u16(vget_low_u16(steps), vget_low_u16(scales)));
            let both: uint16x8_t = vrshrn_high_n_u32::<12>(low, vmull_high_u16(steps, scales));
            vmulq_s16($coeffs, vreinterpretq_s16_u16(both))
        }};
    }
    let (c0, c1, c2, c3) = (
        row::<0>(coeffs),
        row::<1>(coeffs),
        row::<2>(coeffs),
        row::<3>(coeffs),
    );
    let (c4, c5, c6, c7) = (
        row::<4>(coeffs),
        row::<5>(coeffs),
        row::<6>(coeffs),
        row::<7>(coeffs),
    );
    let (r0, r1) = (dequantized!(c0, 0), dequantized!(c1, 1));
    let (r2, r3) = (dequantized!(c2, 2), dequantized!(c3, 3));
    let below: uint64x2_t = vreinterpretq_u64_s16(vorrq_s16(vorrq_s16(c1, c2), c3));
    let bottom: uint64x2_t = vreinterpretq_u64_s16(vorrq_s16(vorrq_s16(c4, c5), vorrq_s16(c6, c7)));
    let right: uint64x1_t = vorr_u64(
        vget_high_u64(vreinterpretq_u64_s16(c0)),
        vget_high_u64(below),
    );
    let bottom: uint64x1_t = vorr_u64(vget_low_u64(bottom), vget_high_u64(bottom));
    if vget_lane_u64::<0>(vorr_u64(right, bottom)) != 0 {
        let (r4, r5) = (dequantized!(c4, 4), dequantized!(c5, 5));
        let (r6, r7) = (dequantized!(c6, 6), dequantized!(c7, 7));
        return samples!(pass!(transpose!(pass!([r0, r1, r2, r3, r4, r5, r6, r7]))));
    }
    let beside: int16x4_t = vset_lane_s16::<0>(0, vget_low_s16(c0));
    let but_the_dc: uint64x1_t = vorr_u64(vget_low_u64(below), vreinterpret_u64_s16(beside));
    if vget_lane_u64::<0>(but_the_dc) != 0 {
        return samples!(pass_of_four!(transpose_four!(pass_of_four!([
            r0, r1, r2, r3
        ]))));
    }
    let sample: int8x8_t = vqshrn_n_s16::<FINAL_SHIFT>(vdupq_laneq_s16::<0>(r0));
    let samples: uint8x8_t = veor_u8(vreinterpret_u8_s8(sample), vdup_n_u8(0x80));
    [vdupq_lane_u64::<0>(vreinterpret_u64_u8(samples)); 4]
}

/// A row of a block in natural order.
#[inline]
#[target_feature(enable = "neon")]
fn row<const ROW: usize>(from: &[i16; 64]) -> int16x8_t {
    const { assert!(ROW < 8) };
    // SAFETY: reads eight words that lie inside the array (asserted above).
    unsafe { vld1q_s16(from.as_ptr().add(8 * ROW)) }
}

/// A row of a table in natural order.
#[inline]
#[target_feature(enable = "neon")]
fn steps<const ROW: usize>(from: &[u16; 64]) -> uint16x8_t {
    const { assert!(ROW < 8) };
    // SAFETY: reads eight words that lie inside the array (asserted above).
    unsafe { vld1q_u16(from.as_ptr().add(8 * ROW)) }
}

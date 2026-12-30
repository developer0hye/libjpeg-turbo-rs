//! The NEON kernel of the progressive AC scans ([`crate::encode::ac_scan`]).

use core::arch::aarch64::*;

use crate::encode::ac_scan::Magnitudes;

/// What [`crate::encode::ac_scan::scalar_magnitudes`] computes.
#[inline(always)]
pub(crate) fn magnitudes(block: &[i16; 64], al: u8) -> Magnitudes {
    // SAFETY: every AArch64 processor that this module is built for has NEON.
    unsafe { magnitudes_neon(block, al) }
}

#[target_feature(enable = "neon")]
#[inline]
fn magnitudes_neon(block: &[i16; 64], al: u8) -> Magnitudes {
    let shift: int16x8_t = vdupq_n_s16(-i16::from(al));
    let one: uint8x16_t = vdupq_n_u8(1);
    let mut nonzero: [uint8x16_t; 4] = [one; 4];
    let mut ones: [uint8x16_t; 4] = [one; 4];
    let mut odd: [uint8x16_t; 4] = [one; 4];
    let mut negative: [uint8x16_t; 4] = [one; 4];
    for (index, row) in block.chunks_exact(16).enumerate() {
        let (a, b): (int16x8_t, int16x8_t) = load(row.try_into().expect("a chunk has 16 items"));
        negative[index] = vuzp2q_u8(vreinterpretq_u8_s16(a), vreinterpretq_u8_s16(b));
        // The magnitude of -32,768 is right as a word without a sign.
        let a: uint16x8_t = vshlq_u16(vreinterpretq_u16_s16(vabsq_s16(a)), shift);
        let b: uint16x8_t = vshlq_u16(vreinterpretq_u16_s16(vabsq_s16(b)), shift);
        // Saturation makes no 0 and no 1 of another magnitude.
        let bytes: uint8x16_t = vqmovn_high_u16(vqmovn_u16(a), b);
        nonzero[index] = vtstq_u8(bytes, bytes);
        ones[index] = vceqq_u8(bytes, one);
        odd[index] = vtstq_u8(
            vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)),
            one,
        );
        negative[index] = vcltzq_s8(vreinterpretq_s8_u8(negative[index]));
    }
    Magnitudes {
        nonzero: bits(nonzero),
        one: bits(ones),
        odd: bits(odd),
        negative: bits(negative),
    }
}

/// One bit for each byte, which must be 0 or 0xFF.
#[target_feature(enable = "neon")]
#[inline]
fn bits(bytes: [uint8x16_t; 4]) -> u64 {
    let place: uint8x16_t = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
    let [a, b, c, d] = bytes.map(|bytes| vandq_u8(bytes, place));
    let sums: uint8x16_t = vpaddq_u8(vpaddq_u8(a, b), vpaddq_u8(c, d));
    vgetq_lane_u64::<0>(vreinterpretq_u64_u8(vpaddq_u8(sums, sums)))
}

#[target_feature(enable = "neon")]
#[inline]
fn load(from: &[i16; 16]) -> (int16x8_t, int16x8_t) {
    // SAFETY: both halves of the array are read once.
    unsafe { (vld1q_s16(from.as_ptr()), vld1q_s16(from.as_ptr().add(8))) }
}

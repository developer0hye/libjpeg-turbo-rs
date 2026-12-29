//! NEON colour conversion of the encoder: RGB, RGBA, BGR and BGRA to YCbCr.
//!
//! The scalar reference computes, with 16 fractional bits,
//!
//! ```text
//! Y  = ( 19595 R + 38470 G +  7471 B              + 32768) >> 16
//! Cb = (-11059 R - 21709 G + 32768 B + (128 << 16) + 32767) >> 16
//! Cr = ( 32768 R - 27439 G -  5329 B + (128 << 16) + 32767) >> 16
//! ```
//!
//! The factors of Y add up to 65536 and those of Cb and Cr to 0, so green can
//! be taken out of all three. What is left has one factor less, and the 0.5 is
//! a shift. With `r = R - G`, `b = B - G` and `high(x, c) = (2 c x) >> 16`:
//!
//! ```text
//! Y  = G + ((19595 r + 7471 b + 32768) >> 16)
//! Cb = 128 + ((b - high(r, 11059)) >> 1)
//! Cr = 128 + ((r - high(b,  5329)) >> 1)
//! ```
//!
//! `high` rounds down, but never across a value that would change the result:
//! `every_colour_equals_the_reference` compares all 2^24 colours. `SQDMULH`
//! computes `high` and `SHSUB` the halved difference, so Cb and Cr need no
//! arithmetic wider than 16 bits.

use core::arch::aarch64::*;

/// Factors of `r` and `b` in Y, of `r` in Cb and of `b` in Cr.
static FACTORS: [i16; 8] = [19595, 7471, 11059, 5329, 0, 0, 0, 0];

/// Pixels that are converted at once.
const STEP: usize = 16;

/// Bytes that [`separate`] may read. `vld3q_u8` needs 48, but the standard
/// library may implement it as a copy of 64, which AddressSanitizer reported
/// at the end of an image.
const WINDOW: usize = 64;

/// Y, Cb and Cr of 16 pixels.
#[target_feature(enable = "neon")]
#[inline]
fn convert(r: uint8x16_t, g: uint8x16_t, b: uint8x16_t, factors: int16x8_t) -> [uint8x16_t; 3] {
    let signed = |x: uint16x8_t| vreinterpretq_s16_u16(x);
    let r_low: int16x8_t = signed(vsubl_u8(vget_low_u8(r), vget_low_u8(g)));
    let r_high: int16x8_t = signed(vsubl_high_u8(r, g));
    let b_low: int16x8_t = signed(vsubl_u8(vget_low_u8(b), vget_low_u8(g)));
    let b_high: int16x8_t = signed(vsubl_high_u8(b, g));

    let luma = |r: int16x8_t, b: int16x8_t| {
        let low: int32x4_t = vmull_laneq_s16::<0>(vget_low_s16(r), factors);
        let low: int32x4_t = vmlal_laneq_s16::<1>(low, vget_low_s16(b), factors);
        let high: int32x4_t = vmull_high_laneq_s16::<0>(r, factors);
        let high: int32x4_t = vmlal_high_laneq_s16::<1>(high, b, factors);
        vrshrn_high_n_s32::<16>(vrshrn_n_s32::<16>(low), high)
    };
    // The low bytes are enough: every sum fits into eight bits in the end.
    let bytes = |low: int16x8_t, high: int16x8_t| {
        vuzp1q_u8(vreinterpretq_u8_s16(low), vreinterpretq_u8_s16(high))
    };
    let half: uint8x16_t = vdupq_n_u8(128);
    [
        vaddq_u8(g, bytes(luma(r_low, b_low), luma(r_high, b_high))),
        veorq_u8(
            half,
            bytes(
                vhsubq_s16(b_low, vqdmulhq_laneq_s16::<2>(r_low, factors)),
                vhsubq_s16(b_high, vqdmulhq_laneq_s16::<2>(r_high, factors)),
            ),
        ),
        veorq_u8(
            half,
            bytes(
                vhsubq_s16(r_low, vqdmulhq_laneq_s16::<3>(b_low, factors)),
                vhsubq_s16(r_high, vqdmulhq_laneq_s16::<3>(b_high, factors)),
            ),
        ),
    ]
}

/// The red, green and blue bytes of the first 16 pixels of `BYTES` each. `RED`
/// is the place of red in a pixel, 0 or 2; blue has the other.
#[target_feature(enable = "neon")]
#[inline]
fn separate<const BYTES: usize, const RED: usize>(pixels: &[u8; WINDOW]) -> [uint8x16_t; 3] {
    let from: *const u8 = pixels.as_ptr();
    let (first, green, third): (uint8x16_t, uint8x16_t, uint8x16_t) = if BYTES == 3 {
        // SAFETY: reads at most `WINDOW` bytes through the reference.
        let pixels: uint8x16x3_t = unsafe { vld3q_u8(from) };
        (pixels.0, pixels.1, pixels.2)
    } else {
        // Not `vld4q_u8`: LLVM sees that alpha is not used and then moves the
        // other bytes one by one.
        // SAFETY: reads the `WINDOW` bytes behind the reference.
        let [p0, p1, p2, p3]: [uint8x16_t; 4] = unsafe {
            [
                vld1q_u8(from),
                vld1q_u8(from.add(16)),
                vld1q_u8(from.add(32)),
                vld1q_u8(from.add(48)),
            ]
        };
        let (even_low, even_high): (uint8x16_t, uint8x16_t) =
            (vuzp1q_u8(p0, p1), vuzp1q_u8(p2, p3));
        let (odd_low, odd_high): (uint8x16_t, uint8x16_t) = (vuzp2q_u8(p0, p1), vuzp2q_u8(p2, p3));
        (
            vuzp1q_u8(even_low, even_high),
            vuzp1q_u8(odd_low, odd_high),
            vuzp2q_u8(even_low, even_high),
        )
    };
    if RED == 0 {
        [first, green, third]
    } else {
        [third, green, first]
    }
}

#[target_feature(enable = "neon")]
#[inline]
fn store(plane: &mut [u8], at: usize, bytes: uint8x16_t) {
    let to: &mut [u8; STEP] = (&mut plane[at..at + STEP]).try_into().expect("a step");
    // SAFETY: sixteen bytes are writable through the reference.
    unsafe { vst1q_u8(to.as_mut_ptr(), bytes) }
}

/// Convert the first `width` pixels, `BYTES` and `RED` as for [`separate`].
///
/// # Panics
///
/// If one of the slices is too short for `width` pixels.
#[target_feature(enable = "neon")]
fn convert_row<const BYTES: usize, const RED: usize>(
    pixels: &[u8],
    y: &mut [u8],
    cb: &mut [u8],
    cr: &mut [u8],
    width: usize,
) {
    let pixels: &[u8] = &pixels[..width * BYTES];
    let (y, cb, cr): (&mut [u8], &mut [u8], &mut [u8]) =
        (&mut y[..width], &mut cb[..width], &mut cr[..width]);
    // Hidden from the compiler: where it knows the factors, it replaces the
    // multiplications by lane with longer sequences.
    let factors: &[i16; 8] = core::hint::black_box(&FACTORS);
    // SAFETY: eight elements are readable through the reference.
    let factors: int16x8_t = unsafe { vld1q_s16(factors.as_ptr()) };

    if width < STEP {
        let mut window: [u8; WINDOW] = [0; WINDOW];
        window[..pixels.len()].copy_from_slice(pixels);
        let [r, g, b] = separate::<BYTES, RED>(&window);
        for (plane, bytes) in [y, cb, cr].into_iter().zip(convert(r, g, b, factors)) {
            let mut step: [u8; STEP] = [0; STEP];
            store(&mut step, 0, bytes);
            plane.copy_from_slice(&step[..width]);
        }
        return;
    }

    let mut at: usize = 0;
    while let Some(window) = pixels.get(BYTES * at..BYTES * at + WINDOW) {
        let [r, g, b] = separate::<BYTES, RED>(window.try_into().expect("a window"));
        let [y_step, cb_step, cr_step] = convert(r, g, b, factors);
        store(y, at, y_step);
        store(cb, at, cb_step);
        store(cr, at, cr_step);
        at += STEP;
    }
    // Less than a window is left. The last step ends with the row, so it may
    // convert some pixels again.
    while at < width {
        at = at.min(width - STEP);
        let mut window: [u8; WINDOW] = [0; WINDOW];
        window[..STEP * BYTES].copy_from_slice(&pixels[BYTES * at..BYTES * (at + STEP)]);
        let [r, g, b] = separate::<BYTES, RED>(&window);
        let [y_step, cb_step, cr_step] = convert(r, g, b, factors);
        store(y, at, y_step);
        store(cb, at, cb_step);
        store(cr, at, cr_step);
        at += STEP;
    }
}

macro_rules! row_functions {
    ($($(#[$doc:meta])* $name:ident: $bytes:literal, $red:literal;)*) => {$(
        $(#[$doc])*
        pub fn $name(pixels: &[u8], y: &mut [u8], cb: &mut [u8], cr: &mut [u8], width: usize) {
            // SAFETY: NEON is mandatory on AArch64; the function has no other
            // requirement.
            unsafe { convert_row::<$bytes, $red>(pixels, y, cb, cr, width) }
        }
    )*};
}

row_functions! {
    neon_rgb_to_ycbcr_row: 3, 0;
    /// Ignores alpha.
    neon_rgba_to_ycbcr_row: 4, 0;
    neon_bgr_to_ycbcr_row: 3, 2;
    /// Ignores alpha.
    neon_bgra_to_ycbcr_row: 4, 2;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_colour_equals_the_reference() {
        let mut row: [u8; 3 * 256] = [0; 3 * 256];
        let mut got: [[u8; 256]; 3] = [[0; 256]; 3];
        let mut want: [[u8; 256]; 3] = [[0; 256]; 3];
        for red in 0..=255u8 {
            for green in 0..=255u8 {
                for (blue, pixel) in row.chunks_exact_mut(3).enumerate() {
                    pixel.copy_from_slice(&[red, green, blue as u8]);
                }
                let [y, cb, cr] = &mut got;
                neon_rgb_to_ycbcr_row(&row, y, cb, cr, 256);
                let [y, cb, cr] = &mut want;
                crate::encode::color::rgb_to_ycbcr_row(&row, y, cb, cr, 256);
                assert_eq!(got, want, "red {red}, green {green}");
            }
        }
    }
}

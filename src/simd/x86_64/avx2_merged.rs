//! AVX2 merged upsampling: chroma of half the width replicated instead of
//! filtered, and the YCbCr -> RGB conversion, in one pass (`jdmerge.c`).
//!
//! What a chroma sample adds to luma is computed once and used for the two
//! (4:2:2) or four (4:2:0) pixels that share it, as in libjpeg-turbo's
//! `jdmrgext-avx2.asm`. The arithmetic is that of [`super::avx2_color`], where
//! even and odd pixels are in registers of their own, so a register of 16
//! chroma samples as words serves both without being expanded.

use super::avx2_color::{
    add_luma, chroma_parts, convert_pixel, pair_low_bytes, split_luma, store_pixels, Colors,
    SHORTEST,
};
use super::ymm;
use core::arch::x86_64::*;

/// Pixels of a step.
const PIXELS: usize = 32;

/// What 16 chroma samples add to the pixels that share them.
#[inline]
#[target_feature(enable = "avx2")]
fn parts(cb: &[u8; PIXELS / 2], cr: &[u8; PIXELS / 2]) -> Colors {
    let middle: __m256i = _mm256_set1_epi16(128);
    let cb: __m256i = _mm256_sub_epi16(ymm::load_widened(cb), middle);
    let cr: __m256i = _mm256_sub_epi16(ymm::load_widened(cr), middle);
    chroma_parts(cb, cr, pair_low_bytes(cb, cr))
}

#[inline]
#[target_feature(enable = "avx2")]
fn convert_step(y: &[u8; PIXELS], parts: Colors, out: &mut [u8; 3 * PIXELS]) {
    let [y0, y1] = split_luma(ymm::load(y));
    store_pixels::<{ 3 * PIXELS }, false, false>(add_luma(y0, parts), add_luma(y1, parts), out);
}

/// The pixels behind the last whole step of a row.
#[inline]
#[target_feature(enable = "avx2")]
fn convert_rest(y: &[u8], parts: Colors, out: &mut [u8]) {
    if let (Ok(y), Ok(out)) = (y.try_into(), <&mut [u8; 3 * PIXELS]>::try_from(&mut *out)) {
        convert_step(y, parts, out);
    } else {
        let mut pixels: [u8; 3 * PIXELS] = [0; 3 * PIXELS];
        convert_step(&ymm::padded(y), parts, &mut pixels);
        out.copy_from_slice(&pixels[..out.len()]);
    }
}

/// Converts the rows of luma that share a row of chroma, of which there is one
/// (4:2:2) or two (4:2:0, `second`). All rows of luma have the same length, the
/// slices for the pixels three times that.
#[target_feature(enable = "avx2")]
fn convert_rows(
    (y, out): (&[u8], &mut [u8]),
    second: Option<(&[u8], &mut [u8])>,
    cb: &[u8],
    cr: &[u8],
) {
    // Steps begin at even pixels. A last pixel that has its chroma sample for
    // itself is converted alone, so that the last step ends with the others.
    let (width, column): (usize, usize) = (y.len(), y.len() / 2);
    if width > PIXELS && width % 2 == 1 {
        let even: usize = width - 1;
        let convert_last = |y: &[u8], out: &mut [u8]| {
            convert_pixel::<false, false>(y[even], cb[column], cr[column], &mut out[3 * even..]);
        };
        convert_last(y, out);
        let second = second.map(|(y1, out1)| {
            convert_last(y1, out1);
            (&y1[..even], &mut out1[..3 * even])
        });
        let first = (&y[..even], &mut out[..3 * even]);
        return convert_rows(first, second, &cb[..column], &cr[..column]);
    }
    let last: Option<(usize, Colors)> = (width % PIXELS > 0).then(|| {
        let at: usize = width.saturating_sub(PIXELS);
        let (cb, cr) = (&cb[at / 2..], &cr[at / 2..]);
        match (cb.try_into(), cr.try_into()) {
            (Ok(cb), Ok(cr)) => (at, parts(cb, cr)),
            _ => (at, parts(&ymm::padded(cb), &ymm::padded(cr))),
        }
    });
    let chroma = ymm::chunks(cb).zip(ymm::chunks(cr));
    let first = ymm::chunks(y).zip(ymm::chunks_mut(&mut *out));
    if let Some((y1, out1)) = second {
        let both = first.zip(ymm::chunks(y1).zip(ymm::chunks_mut(&mut *out1)));
        for (((y, out), (y1, out1)), (cb, cr)) in both.zip(chroma) {
            let parts: Colors = parts(cb, cr);
            convert_step(y, parts, out);
            convert_step(y1, parts, out1);
        }
        if let Some((at, parts)) = last {
            convert_rest(&y1[at..], parts, &mut out1[3 * at..]);
        }
    } else {
        for ((y, out), (cb, cr)) in first.zip(chroma) {
            convert_step(y, parts(cb, cr), out);
        }
    }
    if let Some((at, parts)) = last {
        convert_rest(&y[at..], parts, &mut out[3 * at..]);
    }
}

/// Merged 4:2:2 row to RGB; the scalar path runs without AVX2 and for rows of
/// fewer than [`SHORTEST`] pixels.
///
/// # Panics
///
/// If a slice is too short: `width` luma samples, `width.div_ceil(2)` of each
/// chroma plane and `3 * width` bytes of output are needed (P4-135). The slices
/// are cut to that length before anything is written.
pub fn avx2_merged_h2v1_ycbcr_to_rgb(
    y_row: &[u8],
    cb_row: &[u8],
    cr_row: &[u8],
    rgb_out: &mut [u8],
    width: usize,
) {
    let columns: usize = width.div_ceil(2);
    let (y, cb, cr) = (&y_row[..width], &cb_row[..columns], &cr_row[..columns]);
    let out: &mut [u8] = &mut rgb_out[..rgb_bytes(width)];
    if width >= SHORTEST && crate::cpu_has!("avx2") {
        // SAFETY: AVX2 confirmed immediately above, which is all that the
        // kernel asks for.
        unsafe { convert_rows((y, out), None, cb, cr) }
    } else {
        crate::decode::merged_upsample::merged_h2v1_ycbcr_to_rgb(y, cb, cr, out, width);
    }
}

/// Merged pair of 4:2:0 rows to RGB; the scalar path runs without AVX2 and for
/// rows of fewer than [`SHORTEST`] pixels.
///
/// # Panics
///
/// If a slice is too short, as for [`avx2_merged_h2v1_ycbcr_to_rgb`]. Both rows
/// of a pair are checked: a check of the first alone once let a safe caller
/// reach past a short second one (P4-191 criterion 5;
/// `avx2_merged_h2v2_short_second_*_is_refused` in
/// src/simd/kernel_bounds_tests.rs pin it).
pub fn avx2_merged_h2v2_ycbcr_to_rgb(
    y_row0: &[u8],
    y_row1: &[u8],
    cb_row: &[u8],
    cr_row: &[u8],
    rgb_out0: &mut [u8],
    rgb_out1: &mut [u8],
    width: usize,
) {
    let columns: usize = width.div_ceil(2);
    let (y0, y1) = (&y_row0[..width], &y_row1[..width]);
    let (cb, cr) = (&cb_row[..columns], &cr_row[..columns]);
    let out0: &mut [u8] = &mut rgb_out0[..rgb_bytes(width)];
    let out1: &mut [u8] = &mut rgb_out1[..rgb_bytes(width)];
    if width >= SHORTEST && crate::cpu_has!("avx2") {
        // SAFETY: AVX2 confirmed immediately above, which is all that the
        // kernel asks for.
        unsafe { convert_rows((y0, out0), Some((y1, out1)), cb, cr) }
    } else {
        crate::decode::merged_upsample::merged_h2v2_ycbcr_to_rgb(y0, y1, cb, cr, out0, out1, width);
    }
}

/// `3 * width`, which must not wrap to a length that a short buffer has.
fn rgb_bytes(width: usize) -> usize {
    width
        .checked_mul(3)
        .expect("the bytes of a row fit in `usize`")
}

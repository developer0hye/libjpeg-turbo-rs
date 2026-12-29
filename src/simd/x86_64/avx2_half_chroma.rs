//! AVX2: a row of pixels from luma and chroma of half its width, in one pass.
//!
//! libjpeg's triangle filter ("fancy upsampling", `h2v2_fancy_upsample` and
//! `h2v1_fancy_upsample` in `jdsample.c`) weighs the nearest and the second
//! nearest row of chroma 3:1 and then, along the row, the nearest and the
//! second nearest column 3:1. Here the first step runs over the whole row and
//! leaves words,
//!
//! ```text
//! s = 3 * near + far - 510     4:2:0
//! s = 3 * near + near - 511    4:2:2, which has one row
//! ```
//!
//! and the second takes 16 columns at a time, together with the color
//! conversion of the 32 pixels that belong to them:
//!
//! ```text
//! even pixel: (3 * s[i] + s[i - 1]) >> 4
//! odd pixel:  (3 * s[i] + s[i + 1] + odd) >> 4     odd = -1 (4:2:0), 4 (4:2:2)
//! ```
//!
//! The constants are libjpeg's rounding, 8/16 and 7/16 for 4:2:0, 1/4 and 2/4
//! for 4:2:2, less the middle of the range: 4 * -510 = 8 - 16 * 128 and
//! 4 * -511 = 4 - 16 * 128. So the results are the samples less 128, as
//! the color conversion needs them, and even and odd pixels are in registers
//! of their own, as it keeps them: nothing is packed into bytes, interleaved
//! and widened again between the two.
//!
//! Prior art: filtering a row vertically into 16-bit sums and doing the rest
//! in one pass is how lamelle-jpeg
//! (<https://github.com/AzAvalon/lamelle-jpeg>) fuses the two; written anew
//! here for separate even and odd pixels.

use super::avx2_color::{
    add_luma, chroma_parts, convert_pixel, pair_low_bytes, split_luma, store_pixels,
};
use super::ymm;
use crate::common::types::PixelFormat;
use crate::simd::{half_chroma_scratch_len, HalfChromaRow};
use core::arch::x86_64::*;

/// Words that a step loads from the sums of a plane: 16 columns, one before
/// them and one behind.
const WINDOW: usize = 18;

// The scratch memory of a plane holds one word before the sums of the row and
// behind them as many as a step from the last column on loads.
const _: () = assert!(half_chroma_scratch_len(0) == 2 * WINDOW);

/// Rounding of the filter for one chroma sampling, see the module's comment.
#[derive(Clone, Copy)]
struct Rounding {
    middle: i16,
    odd: i16,
}
const H2V2: Rounding = Rounding {
    middle: -510,
    odd: -1,
};
const H2V1: Rounding = Rounding {
    middle: -511,
    odd: 4,
};

/// `3 * near + far + middle` of `COLUMNS` columns, 32 or 16.
#[inline]
#[target_feature(enable = "avx2")]
fn sum_step<const COLUMNS: usize>(
    near: &[u8; COLUMNS],
    far: &[u8; COLUMNS],
    middle: __m256i,
    to: &mut [i16; COLUMNS],
) {
    let weights: __m256i = _mm256_set1_epi16(0x0103);
    let (near, far) = (ymm::load(near), ymm::load(far));
    let low: __m256i = _mm256_maddubs_epi16(ymm::low_bytes(near, far), weights);
    let high: __m256i = _mm256_maddubs_epi16(ymm::high_bytes(near, far), weights);
    let low: __m256i = _mm256_add_epi16(low, middle);
    let high: __m256i = _mm256_add_epi16(high, middle);
    // Columns 0 to 15 are in the lower halves.
    let to: &mut [i16] = to;
    if let Ok(to) = <&mut [i16; 32]>::try_from(&mut *to) {
        ymm::store_words::<0, 32>(ymm::lower_halves(low, high), to);
        ymm::store_words::<16, 32>(ymm::upper_halves(low, high), to);
    } else if let Ok(to) = <&mut [i16; 16]>::try_from(&mut *to) {
        ymm::store_words::<0, 16>(ymm::lower_halves(low, high), to);
    } else {
        unreachable!("32 or 16 columns");
    }
}

/// [`sum_step`] for a row; as in [`convert_row`], the last step ends with it.
#[target_feature(enable = "avx2")]
fn sum_row<const COLUMNS: usize>(near: &[u8], far: &[u8], middle: i16, to: &mut [i16]) {
    let middles: __m256i = _mm256_set1_epi16(middle);
    let rows = ymm::chunks(near).zip(ymm::chunks(far));
    for ((near, far), to) in rows.zip(ymm::chunks_mut(to)) {
        sum_step::<COLUMNS>(near, far, middles, to);
    }
    if near.len().is_multiple_of(COLUMNS) {
        return;
    }
    if let (Some(near), Some(far), Some(to)) =
        (near.last_chunk(), far.last_chunk(), to.last_chunk_mut())
    {
        sum_step::<COLUMNS>(near, far, middles, to);
    } else {
        // Copying so few columns into a buffer and back takes longer.
        for ((&near, &far), to) in near.iter().zip(far).zip(to) {
            *to = 3 * i16::from(near) + i16::from(far) + middle;
        }
    }
}

/// The vertical half of the filter for a row, to `to[1..]`. The first and the
/// last column are repeated once: at the edge they are their own neighbour.
#[target_feature(enable = "avx2")]
fn sum_plane(near: &[u8], far: &[u8], middle: i16, to: &mut [i16]) {
    let columns: usize = near.len();
    let sums: &mut [i16] = &mut to[1..=columns];
    if columns >= 32 {
        sum_row::<32>(near, far, middle, sums);
    } else {
        sum_row::<16>(near, far, middle, sums);
    }
    to[0] = to[1];
    to[columns + 1] = to[columns];
}

/// The horizontal half of the filter: samples of 16 even and 16 odd pixels,
/// less 128.
#[inline]
#[target_feature(enable = "avx2")]
fn filter_columns(sums: &[i16; WINDOW], odd: __m256i) -> [__m256i; 2] {
    let center: __m256i = ymm::load_words::<1, WINDOW>(sums);
    let three: __m256i = _mm256_add_epi16(_mm256_add_epi16(center, center), center);
    let left: __m256i = ymm::load_words::<0, WINDOW>(sums);
    let right: __m256i = ymm::load_words::<2, WINDOW>(sums);
    [
        _mm256_srai_epi16::<4>(_mm256_add_epi16(three, left)),
        _mm256_srai_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(three, odd), right)),
    ]
}

/// Converts `PIXELS` pixels, 32 or 16.
#[inline]
#[target_feature(enable = "avx2")]
fn convert_step<
    const PIXELS: usize,
    const OUT: usize,
    const BLUE_FIRST: bool,
    const FILLER_FIRST: bool,
>(
    y: &[u8; PIXELS],
    cb: &[i16; WINDOW],
    cr: &[i16; WINDOW],
    odd: __m256i,
    out: &mut [u8; OUT],
) {
    let [cb0, cb1] = filter_columns(cb, odd);
    let [cr0, cr1] = filter_columns(cr, odd);
    // The samples fit in bytes. Two packs and two unpacks are fewer
    // instructions than masks, shifts and ors, but all run on the shuffle
    // port, which storing pixels of four bytes keeps busy already.
    let [pairs0, pairs1]: [__m256i; 2] = if OUT / PIXELS == 3 {
        let cb: __m256i = ymm::pack_words(cb0, cb1);
        let cr: __m256i = ymm::pack_words(cr0, cr1);
        [ymm::low_bytes(cb, cr), ymm::high_bytes(cb, cr)]
    } else {
        [pair_low_bytes(cb0, cr0), pair_low_bytes(cb1, cr1)]
    };
    // A register of words holds columns 0 to 15, one of luma pixels 0 to 7 with
    // 8 to 15 behind them, 16 to 23 and 24 to 31.
    let [y0, y1] = split_luma(ymm::load(y));
    store_pixels::<OUT, BLUE_FIRST, FILLER_FIRST>(
        add_luma(y0, chroma_parts(cb0, cr0, pairs0)),
        add_luma(y1, chroma_parts(cb1, cr1, pairs1)),
        out,
    );
}

/// The sums that the step from pixel `at` on loads.
#[inline]
fn window(sums: &[i16], at: usize) -> &[i16; WINDOW] {
    sums[at / 2..]
        .first_chunk()
        .expect("the scratch memory reaches a step behind the row")
}

/// Converts a row from the sums of its chroma columns, in steps of `PIXELS`
/// pixels, which take `OUT` bytes and begin at even pixels. The last step
/// overlaps the one before it, and a pixel that has its column for itself is
/// converted alone.
#[target_feature(enable = "avx2")]
fn convert_row<
    const PIXELS: usize,
    const OUT: usize,
    const BLUE_FIRST: bool,
    const FILLER_FIRST: bool,
>(
    y: &[u8],
    cb: &[i16],
    cr: &[i16],
    odd: i16,
    out: &mut [u8],
) {
    let odd: __m256i = _mm256_set1_epi16(odd);
    let width: usize = y.len();
    if width < PIXELS {
        let y: [u8; PIXELS] = ymm::padded(y);
        let mut pixels: [u8; OUT] = [0; OUT];
        let (cb, cr) = (window(cb, 0), window(cr, 0));
        convert_step::<PIXELS, OUT, BLUE_FIRST, FILLER_FIRST>(&y, cb, cr, odd, &mut pixels);
        out.copy_from_slice(&pixels[..out.len()]);
        return;
    }
    let (y, last_y) = y.split_at(width & !1);
    let (out, last_pixel) = out.split_at_mut(y.len() * (OUT / PIXELS));
    if let [last_y] = last_y {
        let sample = |sums: &[i16]| {
            let (left, center): (i16, i16) = (sums[width / 2], sums[width / 2 + 1]);
            (((3 * center + left) >> 4) + 128) as u8
        };
        convert_pixel::<BLUE_FIRST, FILLER_FIRST>(*last_y, sample(cb), sample(cr), last_pixel);
    }
    let mut at: usize = 0;
    for (y, out) in ymm::chunks(y).zip(ymm::chunks_mut(out)) {
        let (cb, cr) = (window(cb, at), window(cr, at));
        convert_step::<PIXELS, OUT, BLUE_FIRST, FILLER_FIRST>(y, cb, cr, odd, out);
        at += PIXELS;
    }
    if at < y.len() {
        let at: usize = y.len() - PIXELS;
        let (cb, cr) = (window(cb, at), window(cr, at));
        if let (Some(y), Some(out)) = (y.last_chunk(), out.last_chunk_mut()) {
            convert_step::<PIXELS, OUT, BLUE_FIRST, FILLER_FIRST>(y, cb, cr, odd, out);
        }
    }
}

/// [`HalfChromaRow`] for a layout of `OUT / 32` bytes per pixel.
///
/// Safe for every argument: all accesses are to slices cut out here with
/// bounds checks, and the CPU is asked for AVX2.
fn half_chroma_row<
    const OUT: usize,
    const HALF_OUT: usize,
    const BLUE_FIRST: bool,
    const FILLER_FIRST: bool,
>(
    y: &[u8],
    near: [&[u8]; 2],
    far: Option<[&[u8]; 2]>,
    sums: &mut [i16],
    out: &mut [u8],
) {
    let columns: usize = y.len().div_ceil(2);
    let (far, Rounding { middle, odd }) = match far {
        Some(far) => (far, H2V2),
        None => (near, H2V1),
    };
    let [cb, cr] = near.map(|row| &row[..columns]);
    let [cb_far, cr_far] = far.map(|row| &row[..columns]);
    let words: usize = half_chroma_scratch_len(columns);
    let (cb_sums, cr_sums) = sums[..words].split_at_mut(words / 2);
    let out: &mut [u8] = &mut out[..y.len() * (OUT / 32)];
    if !crate::cpu_has!("avx2") {
        panic!("this kernel is chosen on CPUs with AVX2 only");
    }
    // SAFETY: AVX2 confirmed immediately above, which is all that these
    // functions ask for.
    unsafe {
        sum_plane(cb, cb_far, middle, cb_sums);
        sum_plane(cr, cr_far, middle, cr_sums);
        if y.len() >= 32 {
            convert_row::<32, OUT, BLUE_FIRST, FILLER_FIRST>(y, cb_sums, cr_sums, odd, out);
        } else {
            convert_row::<16, HALF_OUT, BLUE_FIRST, FILLER_FIRST>(y, cb_sums, cr_sums, odd, out);
        }
    }
}

/// The kernel for a pixel format, if there is one.
pub(super) fn kernel(format: PixelFormat) -> Option<HalfChromaRow> {
    match format {
        PixelFormat::Rgb => Some(half_chroma_row::<96, 48, false, false>),
        PixelFormat::Bgr => Some(half_chroma_row::<96, 48, true, false>),
        PixelFormat::Rgba | PixelFormat::Rgbx => Some(half_chroma_row::<128, 64, false, false>),
        PixelFormat::Bgra | PixelFormat::Bgrx => Some(half_chroma_row::<128, 64, true, false>),
        PixelFormat::Argb | PixelFormat::Xrgb => Some(half_chroma_row::<128, 64, false, true>),
        PixelFormat::Abgr | PixelFormat::Xbgr => Some(half_chroma_row::<128, 64, true, true>),
        PixelFormat::Rgb565 | PixelFormat::Grayscale | PixelFormat::Cmyk => None,
    }
}

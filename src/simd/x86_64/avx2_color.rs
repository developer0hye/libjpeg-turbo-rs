//! AVX2-accelerated YCbCr -> multi-format color conversion.
//!
//! 32 pixels at a time. The even and the odd pixels stay in registers of their
//! own, as words, from the load to the last pack: splitting a register of
//! bytes takes a mask and a shift instead of shuffles, and no arithmetic needs
//! 32-bit lanes.
//!
//! With `cb` and `cr` for the samples less 128, the words are
//!
//! ```text
//! R = Y + cr + round(cr * 13175 / 2^15)
//! B = Y + cb + round(cb * 25297 / 2^15)
//! G = Y - ((H + ((L + 16383) >> 8)) >> 7),  H = 44 cb +  91 cr
//!                                           L = 13 cb + 105 cr
//! ```
//!
//! where `256 H + L` = 11277 cb + 23401 cr is half of `jdcolor.c`'s sum for
//! green. They equal `jdcolor.c`'s tables for all 256 values of a sample and
//! all 65,536 pairs (`all_colors_equal_the_scalar_conversion`).
//!
//! Prior art: lamelle-jpeg (<https://github.com/AzAvalon/lamelle-jpeg>), after
//! Bun's JPEG decoder (<https://github.com/oven-sh/bun/pull/49024>), computes
//! red and blue with one `vpmulhrsw` each; zune-jpeg
//! (<https://github.com/etemesi254/zune-image>) orders RGB bytes with one
//! shuffle per color in front of blends; the split into even and odd pixels is
//! that of libjpeg-turbo's merged upsampler (`jdmrgext-avx2.asm`). Written anew
//! here; green from sums of byte products is this file's own.

use super::ymm::{self, Table};
use crate::decode::color::ycbcr_to_rgb_pixel;
use core::arch::x86_64::*;

/// Red, green and blue of 16 pixels as words, not yet limited to 0..=255.
pub(super) type Colors = [__m256i; 3];

/// What `cb` and `cr` (samples less 128, as words) add to luma.
///
/// `pairs` holds the low bytes of the same samples, `cb` below `cr`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn chroma_parts(cb: __m256i, cr: __m256i, pairs: __m256i) -> Colors {
    let red: __m256i = _mm256_mulhrs_epi16(cr, _mm256_set1_epi16(13175));
    let blue: __m256i = _mm256_mulhrs_epi16(cb, _mm256_set1_epi16(25297));
    let high: __m256i = _mm256_maddubs_epi16(_mm256_set1_epi16(91 << 8 | 44), pairs);
    let low: __m256i = _mm256_maddubs_epi16(_mm256_set1_epi16(105 << 8 | 13), pairs);
    let low: __m256i = _mm256_srai_epi16::<8>(_mm256_add_epi16(low, _mm256_set1_epi16(16383)));
    [
        _mm256_add_epi16(cr, red),
        _mm256_srai_epi16::<7>(_mm256_add_epi16(high, low)),
        _mm256_add_epi16(cb, blue),
    ]
}

/// Red, green and blue from luma and [`chroma_parts`].
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn add_luma(y: __m256i, [red, green, blue]: Colors) -> Colors {
    [
        _mm256_add_epi16(y, red),
        _mm256_sub_epi16(y, green),
        _mm256_add_epi16(y, blue),
    ]
}

/// Even and odd bytes of `v` as words.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn split_luma(v: __m256i) -> [__m256i; 2] {
    [
        _mm256_and_si256(v, _mm256_set1_epi16(0xFF)),
        _mm256_srli_epi16::<8>(v),
    ]
}

/// The low bytes of the words of `cb` and `cr` side by side, `cb` below `cr`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn pair_low_bytes(cb: __m256i, cr: __m256i) -> __m256i {
    _mm256_or_si256(
        _mm256_and_si256(cb, _mm256_set1_epi16(0xFF)),
        _mm256_slli_epi16::<8>(cr),
    )
}

/// `vpshufb` table for a half that holds eight bytes of one color of every
/// second pixel, then eight bytes of the color that follows it in the output:
/// each pair of bytes goes to its place, `6 * i + 2 * first`, modulo 16.
const fn pairs_to_places(first: usize) -> Table {
    let mut table: [u8; 32] = [0; 32];
    let mut i: usize = 0;
    while i < 8 {
        let place: usize = 2 * ((3 * i + first) % 8);
        table[place] = i as u8;
        table[place + 1] = 8 + i as u8;
        table[16 + place] = i as u8;
        table[16 + place + 1] = 8 + i as u8;
        i += 1;
    }
    Table(table)
}
static FIRST_PAIRS: Table = pairs_to_places(0);
static SECOND_PAIRS: Table = pairs_to_places(1);
static THIRD_PAIRS: Table = pairs_to_places(2);

/// The bytes of 32 pixels of three bytes, given the colors in the order of the
/// bytes. The lower halves of the registers hold pixels 0 to 15, behind each
/// other, the upper halves pixels 16 to 31.
#[inline]
#[target_feature(enable = "avx2")]
fn interleave_three([a0, b0, c0]: Colors, [a1, b1, c1]: Colors) -> [__m256i; 3] {
    // Neighbours in the output: `ab` of an even pixel, its `c` with the `a` of
    // the odd one behind it, `bc` of the odd one.
    let first: __m256i = ymm::shuffle_bytes(ymm::pack_words_unsigned(a0, b0), &FIRST_PAIRS);
    let second: __m256i = ymm::shuffle_bytes(ymm::pack_words_unsigned(c0, a1), &SECOND_PAIRS);
    let third: __m256i = ymm::shuffle_bytes(ymm::pack_words_unsigned(b1, c1), &THIRD_PAIRS);
    [
        ymm::blend_words::<0x24>(ymm::blend_words::<0x92>(first, second), third),
        ymm::blend_words::<0x49>(ymm::blend_words::<0x24>(first, second), third),
        ymm::blend_words::<0x92>(ymm::blend_words::<0x49>(first, second), third),
    ]
}

/// The same for pixels of four bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn interleave_four(even: [__m256i; 4], odd: [__m256i; 4]) -> [__m256i; 4] {
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| (even[i], odd[i]));
    let a: __m256i = ymm::pack_words_unsigned(a.0, a.1);
    let b: __m256i = ymm::pack_words_unsigned(b.0, b.1);
    let c: __m256i = ymm::pack_words_unsigned(c.0, c.1);
    let d: __m256i = ymm::pack_words_unsigned(d.0, d.1);
    let (ab0, ab1) = (ymm::low_bytes(a, b), ymm::high_bytes(a, b));
    let (cd0, cd1) = (ymm::low_bytes(c, d), ymm::high_bytes(c, d));
    let (low0, low1) = (ymm::low_words(ab0, cd0), ymm::low_words(ab1, cd1));
    let (high0, high1) = (ymm::high_words(ab0, cd0), ymm::high_words(ab1, cd1));
    [
        ymm::low_dwords(low0, low1),
        ymm::high_dwords(low0, low1),
        ymm::low_dwords(high0, high1),
        ymm::high_dwords(high0, high1),
    ]
}

/// Stores 32 pixels, or the first 16 of them, in a layout.
///
/// `OUT` is the number of bytes: 96 or 48 for three bytes per pixel, 128 or 64
/// for four, of which the first or the last is filled with 255.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store_pixels<const OUT: usize, const BLUE_FIRST: bool, const FILLER_FIRST: bool>(
    [r0, g0, b0]: Colors,
    [r1, g1, b1]: Colors,
    out: &mut [u8; OUT],
) {
    let (even, odd) = if BLUE_FIRST {
        ([b0, g0, r0], [b1, g1, r1])
    } else {
        ([r0, g0, b0], [r1, g1, b1])
    };
    // One of the four tests holds; the others are gone from the machine code.
    let all: &mut [u8] = out;
    if let Ok(out) = <&mut [u8; 96]>::try_from(&mut *all) {
        let [v0, v1, v2] = interleave_three(even, odd);
        ymm::store_halves::<0, 48, 96>(v0, out);
        ymm::store_halves::<16, 48, 96>(v1, out);
        ymm::store_halves::<32, 48, 96>(v2, out);
        return;
    }
    if let Ok(out) = <&mut [u8; 48]>::try_from(&mut *all) {
        let [v0, v1, v2] = interleave_three(even, odd);
        ymm::store_lower_half::<0, 48>(v0, out);
        ymm::store_lower_half::<16, 48>(v1, out);
        ymm::store_lower_half::<32, 48>(v2, out);
        return;
    }
    let filler: __m256i = _mm256_set1_epi16(0xFF);
    let four = |[a, b, c]: Colors| -> [__m256i; 4] {
        if FILLER_FIRST {
            [filler, a, b, c]
        } else {
            [a, b, c, filler]
        }
    };
    let [v0, v1, v2, v3] = interleave_four(four(even), four(odd));
    if let Ok(out) = <&mut [u8; 128]>::try_from(&mut *all) {
        ymm::store_halves::<0, 64, 128>(v0, out);
        ymm::store_halves::<16, 64, 128>(v1, out);
        ymm::store_halves::<32, 64, 128>(v2, out);
        ymm::store_halves::<48, 64, 128>(v3, out);
    } else if let Ok(out) = <&mut [u8; 64]>::try_from(&mut *all) {
        ymm::store_lower_half::<0, 64>(v0, out);
        ymm::store_lower_half::<16, 64>(v1, out);
        ymm::store_lower_half::<32, 64>(v2, out);
        ymm::store_lower_half::<48, 64>(v3, out);
    } else {
        unreachable!("16 or 32 pixels of three or four bytes");
    }
}

/// Converts one pixel, the last of a row that shares its chroma sample with
/// none; `pixel` has three or four bytes.
#[inline]
pub(super) fn convert_pixel<const BLUE_FIRST: bool, const FILLER_FIRST: bool>(
    y: u8,
    cb: u8,
    cr: u8,
    pixel: &mut [u8],
) {
    let (r, g, b) = ycbcr_to_rgb_pixel(y, cb, cr);
    let [first, second, third]: [u8; 3] = if BLUE_FIRST { [b, g, r] } else { [r, g, b] };
    if pixel.len() == 3 {
        pixel.copy_from_slice(&[first, second, third]);
    } else if FILLER_FIRST {
        pixel.copy_from_slice(&[255, first, second, third]);
    } else {
        pixel.copy_from_slice(&[first, second, third, 255]);
    }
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
    cb: &[u8; PIXELS],
    cr: &[u8; PIXELS],
    out: &mut [u8; OUT],
) {
    let [y0, y1] = split_luma(ymm::load(y));
    // Less 128, as signed bytes.
    let sign: __m256i = _mm256_set1_epi8(-128);
    let cb: __m256i = _mm256_xor_si256(ymm::load(cb), sign);
    let cr: __m256i = _mm256_xor_si256(ymm::load(cr), sign);
    let cb0: __m256i = _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(cb));
    let cr0: __m256i = _mm256_srai_epi16::<8>(_mm256_slli_epi16::<8>(cr));
    let cb1: __m256i = _mm256_srai_epi16::<8>(cb);
    let cr1: __m256i = _mm256_srai_epi16::<8>(cr);
    store_pixels::<OUT, BLUE_FIRST, FILLER_FIRST>(
        add_luma(y0, chroma_parts(cb0, cr0, pair_low_bytes(cb, cr))),
        add_luma(y1, chroma_parts(cb1, cr1, pair_low_bytes(cb1, cr1))),
        out,
    );
}

/// Converts a row in steps of `PIXELS` pixels, which take `OUT` bytes. The last
/// step ends with the row, whatever the row's length: some pixels are converted
/// twice then.
#[target_feature(enable = "avx2")]
fn convert_row<
    const PIXELS: usize,
    const OUT: usize,
    const BLUE_FIRST: bool,
    const FILLER_FIRST: bool,
>(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
) {
    let planes = ymm::chunks(y).zip(ymm::chunks(cb)).zip(ymm::chunks(cr));
    for (((y, cb), cr), out) in planes.zip(ymm::chunks_mut(out)) {
        convert_step::<PIXELS, OUT, BLUE_FIRST, FILLER_FIRST>(y, cb, cr, out);
    }
    if y.len().is_multiple_of(PIXELS) {
        return;
    }
    if let (Some(y), Some(cb), Some(cr), Some(out)) = (
        y.last_chunk(),
        cb.last_chunk(),
        cr.last_chunk(),
        out.last_chunk_mut(),
    ) {
        convert_step::<PIXELS, OUT, BLUE_FIRST, FILLER_FIRST>(y, cb, cr, out);
    } else {
        let mut pixels: [u8; OUT] = [0; OUT];
        convert_step::<PIXELS, OUT, BLUE_FIRST, FILLER_FIRST>(
            &ymm::padded(y),
            &ymm::padded(cb),
            &ymm::padded(cr),
            &mut pixels,
        );
        out.copy_from_slice(&pixels[..out.len()]);
    }
}

/// Pixels of the shortest row that a kernel converts. It copies a row shorter
/// than a step into a buffer and back, and for fewer pixels that takes longer
/// than the scalar function.
pub(super) const SHORTEST: usize = 10;

/// Generate the AVX2 color conversion function of a pixel format.
macro_rules! avx2_color_convert_fn {
    (
        $(#[$doc:meta])*
        $name:ident, $scalar_fn:path,
        bytes: $bytes:literal, blue_first: $blue_first:literal, filler_first: $filler_first:literal
    ) => {
        $(#[$doc])*
        ///
        /// This is a **safe** function, so it must hold for *every* argument
        /// combination, not only the ones dispatch produces (P4-135): the
        /// kernel takes slices of exactly `width` pixels, cut out here with
        /// bounds checks, and runs only on a CPU with AVX2. Elsewhere, and for
        /// fewer than [`SHORTEST`] pixels, the scalar path runs.
        ///
        /// Feature detection goes through `cpu_has!`, not
        /// `std::arch::is_x86_feature_detected!` directly: the latter lives in
        /// `std` and this crate is `no_std`-capable.
        ///
        /// # Panics
        ///
        /// If a slice is too short for `width` pixels.
        pub fn $name(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8], width: usize) {
            // `width` comes from the frame header; an unchecked product could
            // wrap to a length that a short buffer has.
            let out_bytes: usize = width
                .checked_mul($bytes)
                .expect("the bytes of a row fit in `usize`");
            let (y, cb, cr) = (&y[..width], &cb[..width], &cr[..width]);
            let out: &mut [u8] = &mut out[..out_bytes];
            if width >= SHORTEST && crate::cpu_has!("avx2") {
                // SAFETY: AVX2 confirmed by runtime detection immediately
                // above, which is all that the kernel asks for.
                unsafe {
                    if width >= 32 {
                        convert_row::<32, { 32 * $bytes }, $blue_first, $filler_first>(
                            y, cb, cr, out,
                        );
                    } else {
                        convert_row::<16, { 16 * $bytes }, $blue_first, $filler_first>(
                            y, cb, cr, out,
                        );
                    }
                }
            } else {
                $scalar_fn(y, cb, cr, out, width);
            }
        }
    };
}

avx2_color_convert_fn!(
    /// YCbCr to RGB (3 bytes), one row.
    avx2_ycbcr_to_rgb_row, crate::decode::color::ycbcr_to_rgb_row,
    bytes: 3, blue_first: false, filler_first: false
);
avx2_color_convert_fn!(
    /// YCbCr to BGR (3 bytes), one row.
    avx2_ycbcr_to_bgr_row, crate::decode::color::ycbcr_to_bgr_row,
    bytes: 3, blue_first: true, filler_first: false
);
avx2_color_convert_fn!(
    /// YCbCr to `[R G B 0xFF]`, one row.
    avx2_ycbcr_to_rgba_row, crate::decode::color::ycbcr_to_rgba_row,
    bytes: 4, blue_first: false, filler_first: false
);
avx2_color_convert_fn!(
    /// YCbCr to `[B G R 0xFF]`, one row.
    avx2_ycbcr_to_bgra_row, crate::decode::color::ycbcr_to_bgra_row,
    bytes: 4, blue_first: true, filler_first: false
);
avx2_color_convert_fn!(
    /// YCbCr to `[0xFF R G B]`, one row.
    avx2_ycbcr_to_argb_row, scalar_ycbcr_to_argb_row,
    bytes: 4, blue_first: false, filler_first: true
);
avx2_color_convert_fn!(
    /// YCbCr to `[0xFF B G R]`, one row.
    avx2_ycbcr_to_abgr_row, scalar_ycbcr_to_abgr_row,
    bytes: 4, blue_first: true, filler_first: true
);

// The padding byte of the `X` formats is written as 0xFF, like alpha.
pub use avx2_ycbcr_to_abgr_row as avx2_ycbcr_to_xbgr_row;
pub use avx2_ycbcr_to_argb_row as avx2_ycbcr_to_xrgb_row;
pub use avx2_ycbcr_to_bgra_row as avx2_ycbcr_to_bgrx_row;
pub use avx2_ycbcr_to_rgba_row as avx2_ycbcr_to_rgbx_row;

// Scalar fallbacks for formats that lack a dedicated scalar function.
fn scalar_ycbcr_to_argb_row(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8], width: usize) {
    crate::decode::color::ycbcr_to_generic_4bpp_row(y, cb, cr, out, width, 1, 2, 3, 0);
}
fn scalar_ycbcr_to_abgr_row(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8], width: usize) {
    crate::decode::color::ycbcr_to_generic_4bpp_row(y, cb, cr, out, width, 3, 2, 1, 0);
}

/// P4-135: the safe AVX2 colour wrappers must not be reachable UB.
///
/// Gated on `panic = "unwind"` because the check is observed through
/// `catch_unwind`; an abort-panic target would terminate the runner instead.
#[cfg(all(test, panic = "unwind"))]
mod p4135_soundness_tests {
    /// The proof-of-concept from issue #474, verbatim: empty inputs, a 4-byte
    /// output, and `width = 4096`, with no `unsafe` at the call site.
    ///
    /// It used to compile clean and then read and write far out of bounds.
    /// It must now be *sound* — a panic is an acceptable answer for a safe
    /// function given arguments it cannot satisfy; silent corruption is not.
    /// What this pins is that control never reaches the SIMD loop.
    #[test]
    fn issue_474_poc_is_no_longer_undefined_behaviour() {
        let mut out: [u8; 4] = [0u8; 4];

        // AssertUnwindSafe so the *caller's* buffer crosses the boundary. A
        // `move` closure over a local copy would leave the assertion below
        // comparing two values the function never saw.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            super::avx2_ycbcr_to_rgb_row(&[], &[], &[], &mut out, 4096);
        }));

        assert!(
            result.is_err(),
            "a 4096-pixel request against empty inputs must not report success"
        );
        assert_eq!(
            out, [0u8; 4],
            "the caller's buffer must be untouched by a rejected request"
        );
    }

    /// A well-formed call still produces pixels — the bounds check must reject
    /// impossible requests without disabling the fast path for real ones.
    #[test]
    fn well_formed_rows_still_convert() {
        const W: usize = 64;
        let y: Vec<u8> = (0..W).map(|i| (i * 3) as u8).collect();
        let cb: Vec<u8> = vec![128u8; W];
        let cr: Vec<u8> = vec![128u8; W];
        let mut out: Vec<u8> = vec![0u8; W * 3];

        super::avx2_ycbcr_to_rgb_row(&y, &cb, &cr, &mut out, W);

        // Neutral chroma means R == G == B == Y for every pixel.
        for (i, chunk) in out.chunks_exact(3).enumerate() {
            assert_eq!(
                chunk[0], chunk[1],
                "pixel {i} is not grey under neutral chroma"
            );
            assert_eq!(chunk[1], chunk[2], "pixel {i} is not grey");
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::common::types::PixelFormat;
    use crate::simd::x86_64::{avx2_half_chroma, avx2_merged};
    use crate::simd::{half_chroma_scratch_len, HalfChromaRow};

    /// All 256 values of luma with all 65,536 pairs of chroma, through every
    /// kernel that uses this file's arithmetic, against `jdcolor.c`'s as the
    /// scalar code has it.
    #[test]
    fn all_colors_equal_the_scalar_conversion() {
        if !crate::cpu_has!("avx2") {
            eprintln!("NOTE: no AVX2 on this host; nothing to compare");
            return;
        }
        const WIDTH: usize = 256;
        let half: HalfChromaRow = avx2_half_chroma::kernel(PixelFormat::Rgb).expect("a kernel");
        let mut sums: Vec<i16> = vec![0; half_chroma_scratch_len(WIDTH / 2)];
        let y: Vec<u8> = (0..=255).collect();
        let mut want: Vec<u8> = vec![0; 3 * WIDTH];
        let mut got: Vec<u8> = vec![0; 3 * WIDTH];
        for pair in 0..=u16::MAX {
            let [cb, cr]: [[u8; WIDTH]; 2] = pair.to_le_bytes().map(|v| [v; WIDTH]);
            crate::decode::color::ycbcr_to_rgb_row(&y, &cb, &cr, &mut want, WIDTH);
            super::avx2_ycbcr_to_rgb_row(&y, &cb, &cr, &mut got, WIDTH);
            assert!(got == want, "chroma as wide as luma, {pair:#06x}");

            let near: [&[u8]; 2] = [&cb[..WIDTH / 2], &cr[..WIDTH / 2]];
            half(&y, near, Some(near), &mut sums, &mut got);
            assert!(got == want, "4:2:0, {pair:#06x}");
            half(&y, near, None, &mut sums, &mut got);
            assert!(got == want, "4:2:2, {pair:#06x}");
            avx2_merged::avx2_merged_h2v1_ycbcr_to_rgb(&y, near[0], near[1], &mut got, WIDTH);
            assert!(got == want, "merged, {pair:#06x}");
        }
    }
}

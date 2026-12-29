//! AVX2: a gray sample repeated for every color of a pixel.
//!
//! 32 samples a step. A register of output takes samples from one or from both
//! halves of the register of input; the first case is reached by loading the 16
//! samples it needs into both halves, so one `vpshufb` per register orders all.

use super::ymm::{self, Table};
use crate::common::types::PixelFormat;
use crate::simd::GrayRow;
use core::arch::x86_64::*;

/// Samples of a step.
const PIXELS: usize = 32;

/// `vpshufb` table for the 32 bytes of output from byte `first` on, `BYTES`
/// per pixel. The byte `filler` of a pixel, if there is one, becomes 0.
const fn repeat<const BYTES: usize>(first: usize, filler: usize) -> Table {
    let mut table: [u8; 32] = [0x80; 32];
    let mut i: usize = 0;
    while i < 32 {
        let at: usize = first + i;
        if at % BYTES != filler {
            table[i] = (at / BYTES % 16) as u8;
        }
        i += 1;
    }
    Table(table)
}

const NO_FILLER: usize = usize::MAX;
static THREE_0: Table = repeat::<3>(0, NO_FILLER);
static THREE_32: Table = repeat::<3>(32, NO_FILLER);
static THREE_64: Table = repeat::<3>(64, NO_FILLER);

#[inline]
#[target_feature(enable = "avx2")]
fn three_bytes_step(gray: &[u8; PIXELS], out: &mut [u8; 3 * PIXELS]) {
    // Bytes 0 to 31 take samples 0 to 10; bytes 32 to 47 take 10 to 15 and
    // bytes 48 to 63 take 16 to 21; the last 32 bytes take 21 to 31.
    let first: __m256i = ymm::shuffle_bytes(ymm::load_twice::<0, PIXELS>(gray), &THREE_0);
    let second: __m256i = ymm::shuffle_bytes(ymm::load(gray), &THREE_32);
    let third: __m256i = ymm::shuffle_bytes(ymm::load_twice::<16, PIXELS>(gray), &THREE_64);
    ymm::store::<0, 96>(first, out);
    ymm::store::<32, 96>(second, out);
    ymm::store::<64, 96>(third, out);
}

/// Tables for bytes 0 to 31 and 32 to 63 of pixels with their filler at 0 or 3.
static FOUR: [[Table; 2]; 2] = [
    [repeat::<4>(0, 0), repeat::<4>(32, 0)],
    [repeat::<4>(0, 3), repeat::<4>(32, 3)],
];

#[inline]
#[target_feature(enable = "avx2")]
fn four_bytes_step<const FILLER_FIRST: bool>(gray: &[u8; PIXELS], out: &mut [u8; 4 * PIXELS]) {
    let (tables, filler) = if FILLER_FIRST {
        (&FOUR[0], _mm256_set1_epi32(0xFF))
    } else {
        (&FOUR[1], _mm256_set1_epi32(0xFF << 24))
    };
    let low: __m256i = ymm::load_twice::<0, PIXELS>(gray);
    let high: __m256i = ymm::load_twice::<16, PIXELS>(gray);
    let [first, second]: &'static [Table; 2] = tables;
    let v0: __m256i = _mm256_or_si256(ymm::shuffle_bytes(low, first), filler);
    let v1: __m256i = _mm256_or_si256(ymm::shuffle_bytes(low, second), filler);
    let v2: __m256i = _mm256_or_si256(ymm::shuffle_bytes(high, first), filler);
    let v3: __m256i = _mm256_or_si256(ymm::shuffle_bytes(high, second), filler);
    ymm::store::<0, 128>(v0, out);
    ymm::store::<32, 128>(v1, out);
    ymm::store::<64, 128>(v2, out);
    ymm::store::<96, 128>(v3, out);
}

/// Steps over a row whose pixels take `OUT / 32` bytes. The last step ends with
/// the row, whatever the row's length: some pixels are written twice then.
macro_rules! gray_row {
    ($name:ident, $kernel:ident, $step:expr, $out:literal) => {
        #[target_feature(enable = "avx2")]
        fn $kernel(gray: &[u8], out: &mut [u8]) {
            for (gray, out) in ymm::chunks(gray).zip(ymm::chunks_mut(out)) {
                $step(gray, out);
            }
            if gray.len() % PIXELS == 0 {
                return;
            }
            if let (Some(gray), Some(out)) = (gray.last_chunk(), out.last_chunk_mut()) {
                $step(gray, out);
            } else {
                let mut pixels: [u8; $out] = [0; $out];
                $step(&ymm::padded(gray), &mut pixels);
                out.copy_from_slice(&pixels[..out.len()]);
            }
        }

        /// [`GrayRow`]: safe for every argument, because the kernel works on
        /// slices of the same number of pixels, cut out here with a bounds
        /// check, and the CPU is asked for AVX2.
        fn $name(gray: &[u8], out: &mut [u8]) {
            let out: &mut [u8] = &mut out[..gray.len() * ($out / PIXELS)];
            if !crate::cpu_has!("avx2") {
                panic!("this kernel is chosen on CPUs with AVX2 only");
            }
            // SAFETY: AVX2 confirmed immediately above, which is all that the
            // kernel asks for.
            unsafe { $kernel(gray, out) }
        }
    };
}
gray_row!(three_bytes, three_bytes_kernel, three_bytes_step, 96);
gray_row!(
    filler_first,
    filler_first_kernel,
    four_bytes_step::<true>,
    128
);
gray_row!(
    filler_last,
    filler_last_kernel,
    four_bytes_step::<false>,
    128
);

/// The kernel for a pixel format, if there is one.
pub(super) fn kernel(format: PixelFormat) -> Option<GrayRow> {
    match format {
        PixelFormat::Rgb | PixelFormat::Bgr => Some(three_bytes),
        PixelFormat::Rgba | PixelFormat::Bgra | PixelFormat::Rgbx | PixelFormat::Bgrx => {
            Some(filler_last)
        }
        PixelFormat::Argb | PixelFormat::Abgr | PixelFormat::Xrgb | PixelFormat::Xbgr => {
            Some(filler_first)
        }
        PixelFormat::Rgb565 | PixelFormat::Grayscale | PixelFormat::Cmyk => None,
    }
}

//! x86_64 SIMD implementations (AVX2 + SSE2).
//!
//! Provides AVX2-accelerated kernels for IDCT, color conversion, and upsampling,
//! with SSE2 as a secondary tier and scalar as the final fallback.

pub mod avx2_color;
pub mod avx2_color_encode;
pub(crate) mod avx2_encode_blocks;
pub(crate) mod avx2_encode_float;
mod avx2_encode_single;
mod avx2_gray;
mod avx2_half_chroma;
pub mod avx2_idct;
mod avx2_idct_sums;
pub mod avx2_merged;
pub mod avx2_upsample;
pub(crate) mod bit_ops;
pub mod color;
pub(crate) mod fma_fdct;
pub mod idct;
pub(crate) mod idct_scaled;
pub(crate) mod magnitudes;
pub mod upsample;
mod ymm;

use crate::simd::{EncoderSimdRoutines, SimdRoutines};

/// Return x86_64 SIMD routines.
///
/// Selects AVX2 if available, then SSE2, otherwise falls back to scalar.
pub fn routines() -> SimdRoutines {
    if crate::cpu_has!("avx2") {
        return SimdRoutines {
            idct_islow: avx2_idct::avx2_idct_islow,
            idct_ifast: crate::simd::scalar::scalar_idct_ifast,
            idct_float: crate::simd::scalar::scalar_idct_float,
            ycbcr_to_rgb_row: avx2_color::avx2_ycbcr_to_rgb_row,
            fancy_upsample_h2v1: avx2_upsample::avx2_fancy_upsample_h2v1,
            half_chroma_row: avx2_half_chroma::kernel,
            gray_row: avx2_gray::kernel,
        };
    }

    if crate::cpu_has!("sse2") {
        return SimdRoutines {
            idct_islow: idct::sse2_idct_islow,
            idct_ifast: crate::simd::scalar::scalar_idct_ifast,
            idct_float: crate::simd::scalar::scalar_idct_float,
            ycbcr_to_rgb_row: color::sse2_ycbcr_to_rgb_row,
            fancy_upsample_h2v1: upsample::sse2_fancy_upsample_h2v1,
            half_chroma_row: |_| None,
            gray_row: |_| None,
        };
    }

    crate::simd::scalar::routines()
}

/// Return x86_64 encoder SIMD routines.
pub fn encoder_routines() -> EncoderSimdRoutines {
    let mut routines: EncoderSimdRoutines = crate::simd::scalar::encoder_routines();
    if crate::cpu_has!("avx2") {
        routines.rgb_to_ycbcr_row = avx2_color_encode::avx2_rgb_to_ycbcr_row;
        routines.fdct_quantize = avx2_encode_blocks::avx2_fdct_quantize;
        routines.fdct_ifast_quantize = avx2_encode_blocks::avx2_fdct_ifast_quantize;
        routines.block_rows = avx2_encode_blocks::block_rows;
    }
    // Resolved here, once per kernel set, so a portable build reaches the
    // FMA float FDCT on the CPUs that have it (P4-133, #464). FMA3 shipped
    // before AVX2 on AMD (Piledriver), which has the scalar kernel's twin.
    if avx2_encode_float::is_supported() {
        routines.fdct_float_quantize = avx2_encode_float::avx2_fdct_float_quantize;
    } else if crate::cpu_has!("fma") {
        routines.fdct_float_quantize = fma_fdct::fma_fdct_float_quantize;
    }
    routines
}

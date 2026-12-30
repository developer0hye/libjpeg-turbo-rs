// libjpeg-turbo-rs: alloc prelude (no_std support, issue #356)
//! Shared encoder dispatch and option resolution.

use super::{color, tables};

/// Resolves the luma/chroma quantization tables for a component pair.
///
/// A custom slot wins; otherwise Annex K scaled by quality. Slot 0 is luma,
/// slot 1 chroma — the convention every entry point here shares.
pub(super) fn resolve_quant_tables(
    custom_quant: Option<&[Option<[u16; 64]>; 4]>,
    quality: u8,
) -> ([u16; 64], [u16; 64]) {
    let luma: [u16; 64] = match custom_quant.and_then(|tables| tables[0]) {
        Some(table) => table,
        None => tables::quality_scale_quant_table(&tables::STD_LUMINANCE_QUANT_TABLE, quality),
    };
    let chroma: [u16; 64] = match custom_quant.and_then(|tables| tables[1]) {
        Some(table) => table,
        None => tables::quality_scale_quant_table(&tables::STD_CHROMINANCE_QUANT_TABLE, quality),
    };
    (luma, chroma)
}

/// Color conversion function: (pixels, y, cb, cr, width).
pub(crate) type ColorConvertRowFn = fn(&[u8], &mut [u8], &mut [u8], &mut [u8], usize);

// Both the baseline encoder and standalone YUV conversion select once per
// image. Other layouts use the caller's channel-offset fallback.
pub(crate) fn select_color_row(
    format: super::PixelFormat,
    routines: &crate::simd::EncoderSimdRoutines,
) -> Option<ColorConvertRowFn> {
    use super::PixelFormat;
    match format {
        PixelFormat::Rgb => Some(routines.rgb_to_ycbcr_row),
        PixelFormat::Rgba => Some(select_rgba_to_ycbcr_fn()),
        PixelFormat::Bgr => Some(select_bgr_to_ycbcr_fn()),
        PixelFormat::Bgra => Some(select_bgra_to_ycbcr_fn()),
        _ => None,
    }
}

/// Select the best available RGBA→YCbCr row conversion function.
fn select_rgba_to_ycbcr_fn() -> ColorConvertRowFn {
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    {
        return crate::simd::aarch64::color_encode::neon_rgba_to_ycbcr_row;
    }
    #[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
    {
        return crate::simd::wasm32::color_encode::wasm_rgba_to_ycbcr_row;
    }
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    {
        if crate::cpu_has!("avx2") {
            return crate::simd::x86_64::avx2_color_encode::avx2_rgba_to_ycbcr_row;
        }
    }
    #[allow(unreachable_code)]
    color::rgba_to_ycbcr_row
}

/// Select the best available BGR→YCbCr row conversion function.
fn select_bgr_to_ycbcr_fn() -> ColorConvertRowFn {
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    {
        return crate::simd::aarch64::color_encode::neon_bgr_to_ycbcr_row;
    }
    #[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
    {
        return crate::simd::wasm32::color_encode::wasm_bgr_to_ycbcr_row;
    }
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    {
        if crate::cpu_has!("avx2") {
            return crate::simd::x86_64::avx2_color_encode::avx2_bgr_to_ycbcr_row;
        }
    }
    #[allow(unreachable_code)]
    color::bgr_to_ycbcr_row_scalar
}

/// Select the best available BGRA→YCbCr row conversion function.
fn select_bgra_to_ycbcr_fn() -> ColorConvertRowFn {
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    {
        return crate::simd::aarch64::color_encode::neon_bgra_to_ycbcr_row;
    }
    #[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
    {
        return crate::simd::wasm32::color_encode::wasm_bgra_to_ycbcr_row;
    }
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    {
        if crate::cpu_has!("avx2") {
            return crate::simd::x86_64::avx2_color_encode::avx2_bgra_to_ycbcr_row;
        }
    }
    #[allow(unreachable_code)]
    color::bgra_to_ycbcr_row_scalar
}

#[cfg(all(test, target_arch = "x86_64", feature = "simd"))]
mod tests {
    use super::*;

    /// P4-133 (#464) criterion 2: the FMA twin of the float FDCT+quantise
    /// kernel must be bit-identical to the scalar reference on every block,
    /// because `f32::mul_add` is already a fused single-rounding operation —
    /// the twin only changes how it is *emitted* (one `vfmadd` instead of a
    /// libm `fmaf` call). On a CPU with FMA the FMA-compiled body is called
    /// directly, so the comparison cannot quietly degrade into
    /// scalar-versus-scalar through the safe wrapper's fallback; without FMA
    /// the wrapper is compared and the run says so.
    ///
    /// Uses the encoder's real divisor builder over Annex K tables at five
    /// qualities, so the compared values are the ones `cjpeg -dct float`
    /// parity rests on.
    #[test]
    fn fma_float_fdct_twin_is_bit_identical_to_the_scalar_kernel() {
        use crate::simd::scalar::scalar_fdct_float_quantize;
        use crate::simd::x86_64::fma_fdct::{
            fma_fdct_float_quantize, fma_fdct_float_quantize_inner,
        };

        let cpu_has_fma: bool = crate::cpu_has!("fma");
        if !cpu_has_fma {
            eprintln!("NOTE: no FMA on this CPU; comparing the twin's fallback path only");
        }

        let mut state: u32 = 0x9E37_79B9;
        let mut next_u32 = move || -> u32 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };

        for quality in [25u8, 50, 75, 90, 100] {
            for table in [
                &tables::STD_LUMINANCE_QUANT_TABLE,
                &tables::STD_CHROMINANCE_QUANT_TABLE,
            ] {
                let scaled: [u16; 64] = tables::quality_scale_quant_table(table, quality);
                let divisors: crate::simd::QuantDivisors =
                    super::super::quant_divisors::quant_divisors(crate::DctMethod::Float, &scaled);

                for block_index in 0..400usize {
                    let mut block: [i16; 64] = [0i16; 64];
                    match block_index % 4 {
                        // Full-range level-shifted samples.
                        0 => {
                            for sample in block.iter_mut() {
                                *sample = (next_u32() & 0xff) as i16 - 128;
                            }
                        }
                        // Flat extremes: the largest DC the FDCT can see.
                        1 => {
                            let flat: i16 = if block_index % 8 == 1 { -128 } else { 127 };
                            block = [flat; 64];
                        }
                        // Low-amplitude noise: coefficients that land right at
                        // the `(int)(temp + 16384.5)` rounding boundary.
                        2 => {
                            for sample in block.iter_mut() {
                                *sample = (next_u32() % 7) as i16 - 3;
                            }
                        }
                        // Checkerboard: maximum high-frequency energy.
                        _ => {
                            for (i, sample) in block.iter_mut().enumerate() {
                                let parity: usize = (i / 8 + i % 8) % 2;
                                *sample = if parity == 0 { 127 } else { -128 };
                            }
                        }
                    }

                    let mut scalar_input: [i16; 64] = block;
                    let mut fma_input: [i16; 64] = block;
                    let mut scalar_output: [i16; 64] = [0i16; 64];
                    let mut fma_output: [i16; 64] = [0i16; 64];
                    scalar_fdct_float_quantize(&mut scalar_input, &divisors, &mut scalar_output);
                    if cpu_has_fma {
                        // SAFETY: FMA confirmed above; fixed-size arrays.
                        unsafe {
                            fma_fdct_float_quantize_inner(
                                &mut fma_input,
                                &divisors,
                                &mut fma_output,
                            );
                        }
                    } else {
                        fma_fdct_float_quantize(&mut fma_input, &divisors, &mut fma_output);
                    }
                    assert_eq!(
                        scalar_output, fma_output,
                        "quality {quality} block {block_index}: FMA twin diverged from scalar"
                    );
                }
            }
        }
    }
}

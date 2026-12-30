/// Quality scaling utilities matching libjpeg-turbo's `jpeg_quality_scaling()`.
///
/// These functions convert between user-facing quality ratings (1-100)
/// and the internal linear scale factors used to scale quantization tables.
/// Convert a quality rating (1-100) to a linear scale factor.
///
/// Matches libjpeg-turbo's `jpeg_quality_scaling()`. The returned scale factor
/// is a percentage used to scale the standard quantization tables:
/// - Quality 50 maps to scale factor 100 (tables used as-is)
/// - Quality below 50 increases the scale factor (coarser quantization)
/// - Quality above 50 decreases the scale factor (finer quantization)
///
/// # Arguments
/// * `quality` - Quality rating from 1 to 100. A 0 counts as 1, and a value above
///   100 as 100.
///
/// # Returns
/// Linear scale factor as a percentage (e.g., 100 means use tables unscaled).
pub fn quality_scaling(quality: u8) -> u32 {
    let q: u32 = u32::from(quality.clamp(1, 100));

    if q < 50 {
        5000 / q
    } else {
        200 - q * 2
    }
}

/// Scale a quantization table using a linear scale factor.
///
/// This matches libjpeg-turbo's `jpeg_add_quant_table()` when called with
/// the `force_baseline` parameter.
///
/// # Arguments
/// * `table` - Base quantization table (64 values in natural order)
/// * `scale_factor` - Linear scale factor (from `quality_scaling()`)
/// * `force_baseline` - When true, clamp values to 1-255 for baseline compatibility.
///   When false, clamp to 1-32767 (12-bit max).
pub fn scale_quant_table_linear(
    table: &[u8; 64],
    scale_factor: u32,
    force_baseline: bool,
) -> [u16; 64] {
    // This factor raises a step of 1 to 32,767. A larger one gives the same
    // tables, and its product with a step might not fit.
    const LARGEST_FACTOR: u32 = 3_276_700;
    let scale: i32 = scale_factor.min(LARGEST_FACTOR) as i32;
    let max_val: i32 = if force_baseline { 255 } else { 32767 };
    let mut output: [u16; 64] = [0u16; 64];
    for i in 0..64 {
        let temp: i32 = (table[i] as i32 * scale + 50) / 100;
        output[i] = temp.clamp(1, max_val) as u16;
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_1_gives_5000() {
        assert_eq!(quality_scaling(1), 5000);
    }

    #[test]
    fn quality_50_gives_100() {
        assert_eq!(quality_scaling(50), 100);
    }

    #[test]
    fn quality_75_gives_50() {
        assert_eq!(quality_scaling(75), 50);
    }

    #[test]
    fn quality_100_gives_0() {
        assert_eq!(quality_scaling(100), 0);
    }

    #[test]
    fn quality_0_treated_as_1() {
        assert_eq!(quality_scaling(0), 5000);
    }

    #[test]
    fn force_baseline_clamps_to_255() {
        let table: [u8; 64] = [99; 64];
        let result: [u16; 64] = scale_quant_table_linear(&table, 5000, true);
        // 99 * 5000 / 100 = 4950, clamped to 255
        assert_eq!(result[0], 255);
    }

    /// P4-376: C computes in `long`. In 32 bits the product wrapped for large
    /// factors, a panic in builds with overflow checks.
    #[test]
    fn every_factor_gives_the_steps_of_a_wide_computation() {
        // 0 to 31 and 224 to 255.
        let table: [u8; 64] = core::array::from_fn(|i: usize| (i + i / 32 * 192) as u8);
        let limits: [u32; 7] = [
            2,
            5_000,
            3_276_700,
            8_421_504,
            17_747_799,
            1 << 31,
            u32::MAX - 2,
        ];
        for factor in limits.into_iter().flat_map(|limit| limit - 2..=limit + 2) {
            for (force_baseline, limit) in [(true, 255), (false, 32767)] {
                let wide: [u16; 64] = table.map(|step: u8| {
                    ((u64::from(step) * u64::from(factor) + 50) / 100).clamp(1, limit) as u16
                });
                let ours: [u16; 64] = scale_quant_table_linear(&table, factor, force_baseline);
                assert_eq!(ours, wide, "factor {factor}, baseline {force_baseline}");
            }
        }
    }

    #[test]
    fn no_force_baseline_allows_higher() {
        let table: [u8; 64] = [99; 64];
        let result: [u16; 64] = scale_quant_table_linear(&table, 5000, false);
        // 99 * 5000 / 100 = 4950, clamped to 32767 (so 4950)
        assert_eq!(result[0], 4950);
    }
}

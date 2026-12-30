use super::{DctMethod, QuantDivisors};
use crate::encode::fdct::AANSCALES;
use crate::encode::tables::ZIGZAG_ORDER;

/// Find highest set bit position (1-indexed). Returns 0 for val=0.
/// Port of C libjpeg-turbo's `flss` from jcdctmgr.c.
pub(super) fn flss(val: u16) -> i32 {
    if val == 0 {
        return 0;
    }
    16 - val.leading_zeros() as i32
}

/// Compute adaptive-precision reciprocal for exact SIMD quantization.
/// Port of C libjpeg-turbo's `compute_reciprocal` from jcdctmgr.c.
///
/// Returns (reciprocal, correction, scale, shift).
/// - NEON uses (reciprocal, correction, shift) with per-element variable shift.
/// - AVX2 uses (reciprocal, correction, scale) with two `pmulhuw` ops (matching C).
pub fn compute_reciprocal(divisor: u16) -> (u16, u16, u16, i16) {
    if divisor <= 1 {
        // scale=1 for the identity case (matches C: dtbl[DCTSIZE2*2] = 1)
        return (1, 0, 1, -(core::mem::size_of::<i16>() as i16 * 8));
    }

    let b: i32 = flss(divisor) - 1;
    let r: i32 = 16 + b; // adaptive precision

    let fq: u32 = (1u32 << r) / divisor as u32;
    let fr: u32 = (1u32 << r) % divisor as u32;

    let mut recip: u32 = fq;
    let mut corr: u16 = divisor / 2;
    let mut r: i32 = r;

    if fr == 0 {
        // Divisor is power of two: fq is one bit too large, adjust
        recip >>= 1;
        r -= 1;
    } else if fr <= (divisor as u32 / 2) {
        // Fractional part < 0.5: round down, bump correction
        corr += 1;
    } else {
        // Fractional part > 0.5: round up
        recip += 1;
    }

    let shift: i16 = (r - 16) as i16;
    // Scale for AVX2: replaces per-element variable shift with a second mulhi.
    // scale = 1 << (32 - r), so mulhi(x, scale) == x >> (r - 16) == x >> shift.
    // Matches C: dtbl[DCTSIZE2 * 2] = (DCTELEM)(1 << (sizeof(DCTELEM)*8*2 - r))
    let scale: u16 = (1u32 << (32 - r)) as u16;
    (recip as u16, corr, scale, shift)
}

/// The tables of the quantizer that follows `method`'s transform.
///
/// The divisors are those of `start_pass_fdctmgr` (`jcdctmgr.c`): the
/// accurate transform's output is 8 times the true coefficient, the fast one's
/// has the factors of Arai, Agui and Nakajima as well. Both are kept modulo
/// 65,536, as there.
pub(super) fn quant_divisors(method: DctMethod, quant_table: &[u16; 64]) -> QuantDivisors {
    let mut quant: QuantDivisors = QuantDivisors {
        divisors: core::array::from_fn(|i| match method {
            // DESCALE(quant * aanscale, 14 - 3)
            DctMethod::IsFast => {
                ((i64::from(quant_table[i]) * i64::from(AANSCALES[i]) + (1 << 10)) >> 11) as u16
            }
            DctMethod::IsLow | DctMethod::Float => (u32::from(quant_table[i]) * 8) as u16,
        }),
        reciprocals: [0; 64],
        corrections: [0; 64],
        shifts: [0; 64],
        scales: [0; 64],
        divisors_zigzag: [0; 64],
        reciprocals_zigzag: [0; 64],
        corrections_zigzag: [0; 64],
        shifts_zigzag: [0; 64],
        scales_zigzag: [0; 64],
        float_divisors: compute_float_divisors(quant_table),
        float_divisors_zigzag: [0.0; 64],
    };
    for (zigzag, &natural) in ZIGZAG_ORDER.iter().enumerate() {
        let divisor: u16 = quant.divisors[natural];
        let (reciprocal, correction, scale, shift) = compute_reciprocal(divisor);

        // A divisor of 0 is a multiple of 8,192 behind the accurate transform.
        // C takes it for 1, and the undivided coefficient has more bits than a
        // Huffman code can stand for: `cjpeg` writes a broken file or none. No
        // coefficient reaches half of such a step, so here it becomes 0
        // (P4-349). The fast transform's divisors wrap to small numbers of any
        // kind, 0 is not special among them, and all are taken as in C.
        let is_never_reached: bool = divisor == 0 && method == DctMethod::IsLow;

        // C's constants for a divisor of 1 keep a coefficient as it is, but
        // only where the whole product is at hand. The vector kernels keep the
        // upper half of each product, and with two products a divisor of 2
        // fails as well. There C changes to its scalar quantizer; these
        // constants work in all of them.
        let (one, one_correction, one_shift) = match divisor {
            _ if is_never_reached => (0, 0, 0),
            0 | 1 => (u16::MAX, 1, 0),
            _ => (reciprocal, correction, shift),
        };
        quant.reciprocals[natural] = one;
        quant.corrections[natural] = one_correction;
        quant.shifts[natural] = one_shift;
        quant.scales[natural] = scale;

        let (first, first_correction, second) = match divisor {
            _ if is_never_reached => (0, 0, 0),
            0 | 1 => (u16::MAX, 2, u16::MAX),
            2 => (u16::MAX, 2, 1 << 15),
            _ => (reciprocal, correction, scale),
        };
        quant.divisors_zigzag[zigzag] = divisor;
        quant.reciprocals_zigzag[zigzag] = first;
        quant.corrections_zigzag[zigzag] = first_correction;
        quant.scales_zigzag[zigzag] = second;
        quant.shifts_zigzag[zigzag] = shift;
        quant.float_divisors_zigzag[zigzag] = quant.float_divisors[natural];
    }
    quant
}

/// C `jcdctmgr.c` lines 346–365: float divisor =
/// `1 / (quant[i] * aanscalefactor[row] * aanscalefactor[col] * 8)`.
///
/// For a step of 0 that would be infinite, and what an infinite coefficient
/// becomes as an integer depends on the machine. With 0 the coefficient is 0,
/// as after the accurate transform (P4-349).
pub(super) fn compute_float_divisors(quant_table: &[u16; 64]) -> [f32; 64] {
    const AANSCALEFACTOR: [f64; 8] = [
        1.0,
        1.387039845,
        1.306562965,
        1.175875602,
        1.0,
        0.785694958,
        0.541196100,
        0.275899379,
    ];
    let mut out = [0.0f32; 64];
    #[allow(clippy::needless_range_loop)]
    for row in 0..8 {
        for col in 0..8 {
            let i: usize = row * 8 + col;
            let denom: f64 =
                quant_table[i] as f64 * AANSCALEFACTOR[row] * AANSCALEFACTOR[col] * 8.0;
            out[i] = if quant_table[i] == 0 {
                0.0
            } else {
                (1.0 / denom) as f32
            };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(magnitude + correction) * reciprocal`, of which the upper half is
    /// shifted: the scalar and the NEON quantizer.
    fn one_product(quant: &QuantDivisors, natural: usize, magnitude: usize) -> usize {
        let corrected: u16 = (magnitude as u16).wrapping_add(quant.corrections[natural]);
        let product: u32 = u32::from(corrected) * u32::from(quant.reciprocals[natural]);
        (product >> 16 >> quant.shifts[natural]) as usize
    }

    /// The upper half of the same product, multiplied by the scale: the AVX2
    /// and the WebAssembly quantizer.
    fn two_products(quant: &QuantDivisors, zigzag: usize, magnitude: usize) -> usize {
        let corrected: u16 = (magnitude as u16).wrapping_add(quant.corrections_zigzag[zigzag]);
        let product: u32 = u32::from(corrected) * u32::from(quant.reciprocals_zigzag[zigzag]);
        (((product >> 16) * u32::from(quant.scales_zigzag[zigzag])) >> 16) as usize
    }

    /// All 65,536 steps in all 64 places, behind both integer transforms.
    ///
    /// The quotients never fall while the magnitude grows. So they are right
    /// everywhere if they are right on both sides of each place where the
    /// rounded quotient changes.
    #[test]
    #[cfg_attr(miri, ignore = "millions of integer operations and no unsafe code")]
    fn every_divisor_divides_exactly_with_one_product_and_with_two() {
        // More than either transform makes of 8-bit samples.
        const LARGEST: usize = 16_383;
        for method in [DctMethod::IsLow, DctMethod::IsFast] {
            let mut is_checked: Vec<bool> = vec![false; 1 << 16];
            for step in 0..=u16::MAX {
                let quant: QuantDivisors = quant_divisors(method, &[step; 64]);
                for (zigzag, &natural) in ZIGZAG_ORDER.iter().enumerate() {
                    let divisor: usize = usize::from(quant.divisors[natural]);
                    // The constants depend on the divisor only.
                    if core::mem::replace(&mut is_checked[divisor], true) {
                        continue;
                    }
                    let quotient = |magnitude: usize| match (divisor, method) {
                        (0, DctMethod::IsLow) => 0,
                        (0, _) => magnitude,
                        _ => (magnitude + divisor / 2) / divisor,
                    };
                    let changes = (1..)
                        .map(|quotient| quotient * divisor.max(1) - divisor / 2)
                        .take_while(|&magnitude| magnitude <= LARGEST);
                    for magnitude in changes.flat_map(|at| [at - 1, at]).chain([LARGEST]) {
                        assert_eq!(
                            (
                                one_product(&quant, natural, magnitude),
                                two_products(&quant, zigzag, magnitude)
                            ),
                            (quotient(magnitude), quotient(magnitude)),
                            "{method:?}: {magnitude} / {divisor}"
                        );
                    }
                }
            }
            let checked: usize = is_checked.iter().filter(|&&is_checked| is_checked).count();
            // Multiples of 8, and with the fast transform's factors all numbers.
            let expected: usize = if method == DctMethod::IsLow {
                1 << 13
            } else {
                1 << 16
            };
            assert_eq!(checked, expected, "{method:?}: divisors that occur");
        }
    }
}

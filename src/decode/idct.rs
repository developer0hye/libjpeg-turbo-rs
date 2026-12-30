/// Scalar 8x8 inverse DCT using the AAN (Arai, Agui, Nakajima) algorithm
/// with fixed-point integer arithmetic. Matches libjpeg-turbo's jidctint.c.
///
/// Input: 64 dequantized coefficients in natural (row-major) order.
/// Output: 64 spatial-domain sample values (not yet level-shifted or clamped).
const CONST_BITS: i32 = 13;
const PASS1_BITS: i32 = 2;
const F_0_298: i32 = 2446;
const F_0_390: i32 = 3196;
const F_0_541: i32 = 4433;
const F_0_765: i32 = 6270;
const F_0_899: i32 = 7373;
const F_1_175: i32 = 9633;
const F_1_501: i32 = 12299;
const F_1_847: i32 = 15137;
const F_1_961: i32 = 16069;
const F_2_053: i32 = 16819;
const F_2_562: i32 = 20995;
const F_3_072: i32 = 25172;

#[inline(always)]
fn descale(x: i32, n: i32) -> i32 {
    x.wrapping_add(1 << (n - 1)) >> n
}

/// Perform one pass of the 1-D IDCT on 8 values.
/// Used for both column pass (pass 1) and row pass (pass 2).
/// Uses wrapping arithmetic to match C's implicit i32 overflow behavior,
/// which is safe and correct for the IDCT algorithm (especially with 12-bit input).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn idct_1d(s0: i32, s1: i32, s2: i32, s3: i32, s4: i32, s5: i32, s6: i32, s7: i32) -> [i32; 8] {
    // Even part
    let tmp0 = s0;
    let tmp1 = s2;
    let tmp2 = s4;
    let tmp3 = s6;

    let z1 = (tmp1.wrapping_add(tmp3)).wrapping_mul(F_0_541);
    let tmp2a = z1.wrapping_add(tmp3.wrapping_mul(-F_1_847));
    let tmp3a = z1.wrapping_add(tmp1.wrapping_mul(F_0_765));

    let tmp0a = (tmp0.wrapping_add(tmp2)) << CONST_BITS;
    let tmp1a = (tmp0.wrapping_sub(tmp2)) << CONST_BITS;

    let tmp10 = tmp0a.wrapping_add(tmp3a);
    let tmp13 = tmp0a.wrapping_sub(tmp3a);
    let tmp11 = tmp1a.wrapping_add(tmp2a);
    let tmp12 = tmp1a.wrapping_sub(tmp2a);

    // Odd part
    let z1 = s7.wrapping_add(s1);
    let z2 = s5.wrapping_add(s3);
    let z3 = s7.wrapping_add(s3);
    let z4 = s5.wrapping_add(s1);
    let z5 = (z3.wrapping_add(z4)).wrapping_mul(F_1_175);

    let tmp0 = s7.wrapping_mul(F_0_298);
    let tmp1 = s5.wrapping_mul(F_2_053);
    let tmp2 = s3.wrapping_mul(F_3_072);
    let tmp3 = s1.wrapping_mul(F_1_501);
    let z1 = z1.wrapping_mul(-F_0_899);
    let z2 = z2.wrapping_mul(-F_2_562);
    let z3 = z3.wrapping_mul(-F_1_961).wrapping_add(z5);
    let z4 = z4.wrapping_mul(-F_0_390).wrapping_add(z5);

    let tmp0 = tmp0.wrapping_add(z1).wrapping_add(z3);
    let tmp1 = tmp1.wrapping_add(z2).wrapping_add(z4);
    let tmp2 = tmp2.wrapping_add(z2).wrapping_add(z3);
    let tmp3 = tmp3.wrapping_add(z1).wrapping_add(z4);

    [
        tmp10.wrapping_add(tmp3),
        tmp11.wrapping_add(tmp2),
        tmp12.wrapping_add(tmp1),
        tmp13.wrapping_add(tmp0),
        tmp13.wrapping_sub(tmp0),
        tmp12.wrapping_sub(tmp1),
        tmp11.wrapping_sub(tmp2),
        tmp10.wrapping_sub(tmp3),
    ]
}

/// 12-bit IDCT: uses PASS1_BITS=1 to avoid overflow with 12-bit sample range.
/// Matches C jidctint.c with BITS_IN_JSAMPLE=12.
pub fn idct_8x8_12bit(coeffs: &[i16; 64]) -> [i16; 64] {
    const PASS1_BITS_12: i32 = 1;
    let mut workspace = [0i32; 64];

    // With only the first coefficient row present, the first pass simply
    // shifts row zero and replicates it. Transform that row only once.
    if coeffs[8..].iter().fold(0i16, |any, &v| any | v) == 0 {
        if coeffs[1..8].iter().fold(0i16, |any, &v| any | v) == 0 {
            return [descale(i32::from(coeffs[0]), 3) as i16; 64];
        }
        let [a, b, c, d, e, f, g, h]: [i32; 8] =
            core::array::from_fn(|i| i32::from(coeffs[i]) << PASS1_BITS_12);
        let row = idct_1d(a, b, c, d, e, f, g, h)
            .map(|v| descale(v, CONST_BITS + PASS1_BITS_12 + 3) as i16);
        let mut output = [0i16; 64];
        for line in output.chunks_exact_mut(8) {
            line.copy_from_slice(&row);
        }
        return output;
    }

    // Uniform passes keep all eight columns independent. LLVM can
    // process adjacent columns together with 32-bit intermediates.
    // Column-major storage keeps the eight row DC inputs contiguous.
    for col in 0..8 {
        let s = |row: usize| coeffs[row * 8 + col] as i32;
        let result = idct_1d(s(0), s(1), s(2), s(3), s(4), s(5), s(6), s(7));
        for (row, &value) in result.iter().enumerate() {
            workspace[col * 8 + row] = descale(value, CONST_BITS - PASS1_BITS_12);
        }
    }
    let mut output = [0i16; 64];
    for row in 0..8 {
        let w = |col: usize| workspace[col * 8 + row];
        let result = idct_1d(w(0), w(1), w(2), w(3), w(4), w(5), w(6), w(7));
        for (col, &value) in result.iter().enumerate() {
            output[row * 8 + col] = descale(value, CONST_BITS + PASS1_BITS_12 + 3) as i16;
        }
    }
    // A zero-AC row in jidctint.c rounds the DC directly. The full
    // butterfly gives the same value unless (dc + bias) << CONST_BITS
    // overflows. The bias belongs inside this check. The shift and
    // descale's wrapping addition work modulo 2^32, so an initial wrap
    // on a negative DC may be cancelled by adding the rounding bias.
    // Check all eight DCs together before inspecting ACs.
    let bias = 1 << (PASS1_BITS_12 + 2);
    let magnitude_mask = workspace[..8]
        .iter()
        .fold(0, |mask, &dc| mask | (dc + bias).unsigned_abs());
    if magnitude_mask >= 1 << (31 - CONST_BITS) {
        #[cold]
        fn restore_dc_rows(workspace: &[i32; 64], output: &mut [i16; 64]) {
            for row in 0..8 {
                if (1..8).all(|col| workspace[col * 8 + row] == 0) {
                    output[row * 8..row * 8 + 8]
                        .fill(descale(workspace[row], PASS1_BITS_12 + 3) as i16);
                }
            }
        }
        restore_dc_rows(&workspace, &mut output);
    }
    output
}

// =========================================================================
// IFAST IDCT — matches jidctfst.c (CONST_BITS=8, no rounding in descale)
// =========================================================================
/// AA&N scaling factors (CONST_BITS=14) from jddctmgr.c, used to build
/// IFAST-scaled quantization tables.
pub(crate) const AANSCALES: [i32; 64] = [
    16384, 22725, 21407, 19266, 16384, 12873, 8867, 4520, 22725, 31521, 29692, 26722, 22725, 17855,
    12299, 6270, 21407, 29692, 27969, 25172, 21407, 16819, 11585, 5906, 19266, 26722, 25172, 22654,
    19266, 15137, 10426, 5315, 16384, 22725, 21407, 19266, 16384, 12873, 8867, 4520, 12873, 17855,
    16819, 15137, 12873, 10114, 6967, 3552, 8867, 12299, 11585, 10426, 8867, 6967, 4799, 2446,
    4520, 6270, 5906, 5315, 4520, 3552, 2446, 1247,
];

/// IFAST constants at 8-bit precision.
const IFAST_FIX_1_082: i32 = 277;
const IFAST_FIX_1_414: i32 = 362;
const IFAST_FIX_1_848: i32 = 473;
const IFAST_FIX_2_613: i32 = 669;

/// One AA&N pass. It wraps to 16 bits where `jidctfst.c` assigns to a
/// `DCTELEM`, which three of the products' inputs and the final sums are not.
/// Narrow the column results when storing the workspace and the row
/// results only after shifting.
#[inline(always)]
fn ifast_1d([s0, s1, s2, s3, s4, s5, s6, s7]: [i16; 8]) -> [i32; 8] {
    #[inline(always)]
    fn multiply(value: impl Into<i32>, scale: i32) -> i16 {
        ((value.into() * scale) >> 8) as i16
    }

    let tmp10 = s0.wrapping_add(s4);
    let tmp11 = s0.wrapping_sub(s4);
    let tmp13 = s2.wrapping_add(s6);
    let tmp12 = multiply(i32::from(s2) - i32::from(s6), IFAST_FIX_1_414).wrapping_sub(tmp13);
    let e0 = i32::from(tmp10.wrapping_add(tmp13));
    let e3 = i32::from(tmp10.wrapping_sub(tmp13));
    let e1 = i32::from(tmp11.wrapping_add(tmp12));
    let e2 = i32::from(tmp11.wrapping_sub(tmp12));

    let z13 = s5.wrapping_add(s3);
    let z10 = s5.wrapping_sub(s3);
    let z11 = s1.wrapping_add(s7);
    let z12 = s1.wrapping_sub(s7);
    let o7 = z11.wrapping_add(z13);
    let o11 = multiply(i32::from(z11) - i32::from(z13), IFAST_FIX_1_414);
    let z5 = multiply(i32::from(z10) + i32::from(z12), IFAST_FIX_1_848);
    let o10 = multiply(z12, IFAST_FIX_1_082).wrapping_sub(z5);
    let o12 = multiply(z10, -IFAST_FIX_2_613).wrapping_add(z5);
    let o6 = o12.wrapping_sub(o7);
    let o5 = o11.wrapping_sub(o6);
    let o4 = o10.wrapping_add(o5);
    let [o4, o5, o6, o7] = [o4, o5, o6, o7].map(i32::from);

    [
        e0 + o7,
        e1 + o6,
        e2 + o5,
        e3 - o4,
        e3 + o4,
        e2 - o5,
        e1 - o6,
        e0 - o7,
    ]
}

/// Both AA&N methods dequantize down the columns and then transform
/// across the rows. Group the column inputs so LLVM can process them
/// together. The row operation includes each method's final rounding.
#[inline(always)]
fn aan_idct<T: Copy>(
    dequantize: impl Fn(usize, usize) -> T,
    column_pass: impl Fn([T; 8]) -> [T; 8],
    row_pass: impl Fn([T; 8]) -> [i16; 8],
) -> [i16; 64] {
    let mut output = [0i16; 64];
    let columns: [[T; 8]; 8] =
        core::array::from_fn(|col| column_pass(core::array::from_fn(|row| dequantize(row, col))));
    for (row, line) in output.chunks_exact_mut(8).enumerate() {
        let values = core::array::from_fn(|col| columns[col][row]);
        line.copy_from_slice(&row_pass(values));
    }
    output
}

/// Combined dequantization and fast integer IDCT.
pub fn idct_ifast_8x8(coeffs: &[i16; 64], quant: &[u16; 64]) -> [i16; 64] {
    if coeffs[1..].iter().fold(0i16, |mask, &v| mask | v) == 0 {
        let scale = (i32::from(quant[0]) * AANSCALES[0] + (1 << 11)) >> 12;
        let dc = coeffs[0].wrapping_mul(scale as i16);
        return [dc >> 5; 64];
    }
    aan_idct(
        |row, col| {
            let i = row * 8 + col;
            let scale = (i32::from(quant[i]) * AANSCALES[i] + (1 << 11)) >> 12;
            coeffs[i].wrapping_mul(scale as i16)
        },
        |v| ifast_1d(v).map(|s| s as i16),
        |v| ifast_1d(v).map(|s| (s >> 5) as i16),
    )
}

// =========================================================================
// Float IDCT — matches jidctflt.c
// =========================================================================

/// AA&N scale factors (floating-point) from jddctmgr.c.
const AAN_SCALE_FACTOR: [f64; 8] = [
    1.0,
    1.387039845,
    1.306562965,
    1.175875602,
    1.0,
    0.785694958,
    0.541196100,
    0.275899379,
];

/// One floating-point AA&N pass. Retain the operation order and f32
/// constants of jidctflt.c, including the final two middle outputs.
#[inline(always)]
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn float_1d([s0, s1, s2, s3, s4, s5, s6, s7]: [f32; 8]) -> [f32; 8] {
    let tmp10 = s0 + s4;
    let tmp11 = s0 - s4;
    let tmp13 = s2 + s6;
    let tmp12 = (s2 - s6) * 1.414213562f32 - tmp13;
    let e0 = tmp10 + tmp13;
    let e3 = tmp10 - tmp13;
    let e1 = tmp11 + tmp12;
    let e2 = tmp11 - tmp12;

    let z13 = s5 + s3;
    let z10 = s5 - s3;
    let z11 = s1 + s7;
    let z12 = s1 - s7;
    let o7 = z11 + z13;
    let o11 = (z11 - z13) * 1.414213562f32;
    let z5 = (z10 + z12) * 1.847759065f32;
    let o10 = z5 - z12 * 1.082392200f32;
    let o12 = z5 - z10 * 2.613125930f32;
    let o6 = o12 - o7;
    let o5 = o11 - o6;
    let o4 = o10 - o5;

    [
        e0 + o7,
        e1 + o6,
        e2 + o5,
        e3 + o4,
        e3 - o4,
        e2 - o5,
        e1 - o6,
        e0 - o7,
    ]
}

/// Combined dequantization and floating-point IDCT. Return samples before
/// the caller's level shift and clamp.
pub fn idct_float_8x8(coeffs: &[i16; 64], quant: &[u16; 64]) -> [i16; 64] {
    if coeffs[1..].iter().fold(0i16, |mask, &v| mask | v) == 0 {
        let dc = f32::from(coeffs[0]) * (f32::from(quant[0]) * 0.125) + 128.5;
        return [(dc as i32).wrapping_sub(128) as i16; 64];
    }
    aan_idct(
        |row, col| {
            let i = row * 8 + col;
            let scale = f32::from(quant[i])
                * AAN_SCALE_FACTOR[row] as f32
                * AAN_SCALE_FACTOR[col] as f32
                * 0.125;
            f32::from(coeffs[i]) * scale
        },
        float_1d,
        |mut v| {
            v[0] += 128.5;
            // Even a conversion saturated at i32::MIN must remove the
            // level shift in the same wrapping domain as the final cast.
            float_1d(v).map(|s| (s as i32).wrapping_sub(128) as i16)
        },
    )
}

pub fn idct_8x8(coeffs: &[i16; 64]) -> [i16; 64] {
    // libjpeg-turbo's SIMD islow (the codec djpeg actually runs on every
    // platform — verified bit-identical between x86 SSE2/AVX2 and AArch64
    // NEON on valid input, per P4-19) keeps the pass-1 column workspace in
    // 16-bit lanes: the DC shift is `psllw`/`vshl_n_s16` and
    // the general descale is `packssdw` (x86, which *saturates*) /
    // `vrshrn` (NEON, which *truncates*) — both narrow to i16 before pass
    // 2 reads them, but not the same way on overflow. This scalar path
    // mirrors the NEON/truncating behavior (`as i16`). For valid inputs
    // every pass-1 result fits in i16, so the distinction is a no-op; only
    // corrupt/out-of-range coefficients (e.g. a DC predictor that ran away
    // on a fuzzed bitstream) overflow, and there the i16 wrap matches NEON
    // while x86's saturating pack differs — the per-backend divergence
    // P4-19/P4-20 record. Our NEON port already mirrors this — storing the
    // workspace as i32 here is what made the scalar/x86 paths diverge from C
    // (and from our own NEON path) on such inputs.
    let mut workspace = [0i16; 64];

    // Pass 1: process columns
    for col in 0..8 {
        let s = |row: usize| coeffs[row * 8 + col] as i32;

        if s(1) == 0 && s(2) == 0 && s(3) == 0 && s(4) == 0 && s(5) == 0 && s(6) == 0 && s(7) == 0 {
            // Wrapping i16 shift mirrors `psllw` / `vshl_n_s16`.
            let dcval = (s(0) as i16).wrapping_shl(PASS1_BITS as u32);
            for row in 0..8 {
                workspace[row * 8 + col] = dcval;
            }
            continue;
        }

        let result = idct_1d(s(0), s(1), s(2), s(3), s(4), s(5), s(6), s(7));
        for (row, &val) in result.iter().enumerate() {
            // Narrow to i16 (wrapping) like the SIMD pass-1 pack.
            workspace[row * 8 + col] = descale(val, CONST_BITS - PASS1_BITS) as i16;
        }
    }

    // Pass 2: process rows
    let mut output = [0i16; 64];
    let descale_bits = CONST_BITS + PASS1_BITS + 3;

    for row in 0..8 {
        let w = |col: usize| workspace[row * 8 + col] as i32;

        if w(1) == 0 && w(2) == 0 && w(3) == 0 && w(4) == 0 && w(5) == 0 && w(6) == 0 && w(7) == 0 {
            let dcval = descale(w(0), PASS1_BITS + 3) as i16;
            for col in 0..8 {
                output[row * 8 + col] = dcval;
            }
            continue;
        }

        let result = idct_1d(w(0), w(1), w(2), w(3), w(4), w(5), w(6), w(7));
        for (col, &val) in result.iter().enumerate() {
            output[row * 8 + col] = descale(val, descale_bits) as i16;
        }
    }

    output
}

#[cfg(test)]
#[test]
fn twelve_bit_idct_rounds_extreme_vertical_dc_without_a_shift() {
    // A full row transform on row 4 would wrap its 13-bit left shift
    // and produce 16140. Preserve the scalar zero-AC result.
    let mut block = [0i16; 64];
    let column = [-29923, 30616, 20883, -29158, -7251, 30911, -7624, -3597];
    for (row, value) in block.chunks_exact_mut(8).zip(column) {
        row[0] = value;
    }
    assert_eq!(idct_8x8_12bit(&block)[32..40], [-16628; 8]);

    // First-pass row 4 at -262154, -262152 and -262150. The last
    // shift wraps twice including rounding and needs no correction.
    for (dc, expected) in [(-27976, -16385), (-27975, -16384), (-27974, -16384)] {
        block[0] = dc;
        assert_eq!(idct_8x8_12bit(&block)[32..40], [expected; 8]);
    }
    for value in &mut block {
        *value = -*value;
    }
    // At +262136 the bias alone pushes the shifted value out of range.
    for (dc, expected) in [(27966, 16383), (27967, 16384)] {
        block[0] = dc;
        assert_eq!(idct_8x8_12bit(&block)[32..40], [expected; 8]);
    }
}

#[cfg(test)]
#[test]
fn twelve_bit_idct_matches_scalar_columns_and_rows() {
    // Independent column and row traversal, including full-range
    // synthetic inputs for which the i32 butterflies can wrap.
    let mut state = 0x2e1e7u32;
    let count = if cfg!(miri) { 8 } else { 6144 };
    for sample in 0..count {
        let mut block = [0i16; 64];
        for (i, coeff) in block.iter_mut().enumerate() {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let present = match sample % 7 {
                0 => false,
                1 => i == 0,
                2 => i < 8,
                3 => i % 8 == 0,
                4 => i < 1 + sample % 64 && state >> 30 == 0,
                5 => i == sample % 64,
                _ => true,
            };
            if present {
                *coeff = (state >> 16) as i16 >> (sample % 4);
            }
        }
        let mut work = [[0i32; 8]; 8];
        for x in 0..8 {
            let [a, b, c, d, e, f, g, h]: [i32; 8] =
                core::array::from_fn(|y| i32::from(block[y * 8 + x]));
            for (out, value) in work.iter_mut().zip(idct_1d(a, b, c, d, e, f, g, h)) {
                out[x] = descale(value, 12);
            }
        }
        let mut expected = [0i16; 64];
        for (out, [a, b, c, d, e, f, g, h]) in expected.chunks_exact_mut(8).zip(work) {
            // jidctint.c's zero-row shortcut skips a left shift by 13
            // that could wrap for extreme first-pass values.
            if [b, c, d, e, f, g, h] == [0; 7] {
                out.fill(descale(a, 4) as i16);
            } else {
                out.copy_from_slice(
                    &idct_1d(a, b, c, d, e, f, g, h).map(|v| descale(v, 17) as i16),
                );
            }
        }
        assert_eq!(idct_8x8_12bit(&block), expected, "block {sample}");
    }
}

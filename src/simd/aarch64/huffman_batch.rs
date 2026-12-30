//! NEON staging kernels of the batched Huffman coder
//! ([`crate::encode::huffman_batch`]).
//!
//! [`neon_stage_samples`] goes from samples to staged coefficients without
//! storing anything in between: chroma average, forward DCT, quantization and
//! zigzag order all stay in registers. [`neon_stage_block`] stages a block that
//! was quantized elsewhere.

use core::arch::aarch64::*;

use crate::common::quant_table::ZIGZAG_ORDER;
use crate::encode::huffman_batch::{PLACE_ROOM, STRIDE};

/// The positions of the bits set in a byte, one byte each, lowest first, then
/// zeros.
static SET_BITS: [u64; 256] = {
    let mut table: [u64; 256] = [0; 256];
    let mut byte: usize = 0;
    while byte < 256 {
        let mut bit: u64 = 0;
        let mut found: u32 = 0;
        while bit < 8 {
            if byte >> bit & 1 != 0 {
                table[byte] |= bit << (8 * found);
                found += 1;
            }
            bit += 1;
        }
        byte += 1;
    }
    table
};

#[target_feature(enable = "neon")]
#[inline]
fn load(from: &[i16; 8]) -> int16x8_t {
    // SAFETY: eight elements are readable through the reference.
    unsafe { vld1q_s16(from.as_ptr()) }
}

#[target_feature(enable = "neon")]
#[inline]
fn store(to: &mut [i16; 8], row: int16x8_t) {
    // SAFETY: eight elements are writable through the reference.
    unsafe { vst1q_s16(to.as_mut_ptr(), row) }
}

#[target_feature(enable = "neon")]
#[inline]
fn load_bytes(from: &[u8; 16]) -> uint8x16_t {
    // SAFETY: sixteen bytes are readable through the reference.
    unsafe { vld1q_u8(from.as_ptr()) }
}

#[target_feature(enable = "neon")]
#[inline]
fn store_bytes(to: &mut [u8; 16], bytes: uint8x16_t) {
    // SAFETY: sixteen bytes are writable through the reference.
    unsafe { vst1q_u8(to.as_mut_ptr(), bytes) }
}

/// Quantization by one signed multiplication, for [`neon_stage_samples`].
///
/// The coefficient `x` (the transform's output, eight times the DCT) becomes
/// `sign(x) * ((|x| + d / 2) / d)` with `d` eight times the quantization step,
/// as in `jcdctmgr.c`. Because `d` is even, that is the floor of `v / 2d` with
/// `v = 2(x - [x < 0]) + d + 1`. `v` is odd and `2d` even, so the quotient is
/// never closer to an integer than `1 / 2d`, and a reciprocal of 15 bits gives
/// the same floor for every `|v| < 32768` (`every_divisor_and_input` checks it).
///
/// Aligned, because the kernel reads 32 bytes at once: half of these reads
/// would lie in two cache lines if the rows began 16 bytes behind the start of
/// one.
#[repr(align(64))]
pub(crate) struct StagingQuant {
    rows: [QuantRow; 8],
}

/// One row of [`StagingQuant`], in the order in which it is used.
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct QuantRow {
    /// `d + 1`
    add: [i16; 8],
    /// `2^(15 + shift) / 2d`, rounded, from 2^14 to 2^15 - 1
    reciprocal: [i16; 8],
    /// The negated shift: `SSHL` shifts to the right by it.
    shift: [i16; 8],
}

// `v`, which is at most `2 * 8200 + d + 1`, fits into 16 bits.
const _: () = assert!(2 * 8200 + (StagingQuant::LARGEST as i32) < i16::MAX as i32);

impl StagingQuant {
    /// Largest divisor that is taken. `v` has to fit into 16 bits, and the
    /// transform of 8-bit samples stays within 8192 and a few units of rounding.
    const LARGEST: u16 = 16_000;

    /// `divisors` are eight times the quantization steps, in natural order, as
    /// `quant_divisors` leaves them: steps from 8,192 on have wrapped, as in C.
    ///
    /// `None` if one of them is zero or too large, which only 16-bit tables have.
    pub(crate) fn new(divisors: &[u16; 64]) -> Option<Self> {
        let mut rows: [QuantRow; 8] = [QuantRow {
            add: [0; 8],
            reciprocal: [0; 8],
            shift: [0; 8],
        }; 8];
        for (k, &divisor) in divisors.iter().enumerate() {
            if divisor == 0 || divisor % 8 != 0 || divisor > Self::LARGEST {
                return None;
            }
            let (add, reciprocal, shift): (i16, i16, i16) = quant_step(divisor);
            let row: &mut QuantRow = &mut rows[k / 8];
            row.add[k % 8] = add;
            row.reciprocal[k % 8] = reciprocal;
            row.shift[k % 8] = -shift;
        }
        Some(Self { rows })
    }
}

/// Constants of the kernels.
///
/// They are handed over by reference and not used as constants, because LLVM
/// makes worse code where it knows them: it splats every factor of the
/// transform into a register of its own, and rewrites each pairwise addition
/// of disjoint bits into three other instructions.
#[repr(C, align(64))]
pub(crate) struct Constants {
    /// Where the zigzag order takes its bytes from; see [`Self::new`].
    zigzag: [[u8; 16]; 10],
    /// Factors of the transform: four for the even part, then the odd part's.
    dct: [[i16; 8]; 2],
    /// Bit `k` in byte `k`, twice.
    weights: [u8; 16],
}

impl Constants {
    pub(crate) const fn new() -> Self {
        Self {
            // Rows 0 and 3 of the zigzag order come from the upper half of
            // the block alone, 4 and 7 from the lower half. Rows 1 and 6 have
            // one coefficient from the other half, which is copied; rows 2
            // and 5 need two lookups.
            zigzag: [
                zigzag_indices(0, 0),
                zigzag_indices(1, 0),
                zigzag_indices(2, 0),
                zigzag_indices(2, 32),
                zigzag_indices(3, 0),
                zigzag_indices(4, 32),
                zigzag_indices(5, 0),
                zigzag_indices(5, 32),
                zigzag_indices(6, 32),
                zigzag_indices(7, 32),
            ],
            dct: [
                [
                    F_0_541,
                    F_0_541 + F_0_765,
                    F_0_541 - F_1_847,
                    0,
                    F_1_175 - F_0_899,
                    F_1_175 - F_0_390,
                    F_1_175,
                    F_1_501 - F_0_899 + F_1_175 - F_0_390,
                ],
                [
                    F_1_175 - F_1_961,
                    F_1_175 - F_2_562,
                    F_3_072 - F_2_562 + F_1_175 - F_1_961,
                    0,
                    F_2_053 - F_2_562 + F_1_175 - F_0_390,
                    F_0_298 - F_0_899 - F_1_961 + F_1_175,
                    0,
                    0,
                ],
            ],
            weights: [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128],
        }
    }
}

// `FIX(0.541196100)` and so on: the constants of `jfdctint.c`.
const F_0_298: i16 = 2446;
const F_0_390: i16 = 3196;
const F_0_541: i16 = 4433;
const F_0_765: i16 = 6270;
const F_0_899: i16 = 7373;
const F_1_175: i16 = 9633;
const F_1_501: i16 = 12299;
const F_1_847: i16 = 15137;
const F_1_961: i16 = 16069;
const F_2_053: i16 = 16819;
const F_2_562: i16 = 20995;
const F_3_072: i16 = 25172;

/// Addend, reciprocal and shift for one even divisor.
fn quant_step(divisor: u16) -> (i16, i16, i16) {
    let twice: u32 = 2 * divisor as u32;
    let bits: u32 = 14 + (32 - (twice - 1).leading_zeros());
    let reciprocal: u32 = ((1 << bits) + divisor as u32) / twice;
    ((divisor + 1) as i16, reciprocal as i16, (bits - 15) as i16)
}

/// Where each zigzag position stands in the natural order, as byte indices
/// for lookups in rows 0..=3 (`from` 0) or 4..=7 (`from` 32). Indices of the
/// other half are out of range.
const fn zigzag_indices(row: usize, from: usize) -> [u8; 16] {
    let mut indices: [u8; 16] = [0; 16];
    let mut lane: usize = 0;
    while lane < 8 {
        let natural: usize = ZIGZAG_ORDER[8 * row + lane];
        let byte: usize = (2 * natural).wrapping_sub(2 * from) & 255;
        indices[2 * lane] = byte as u8;
        indices[2 * lane + 1] = (byte + 1) as u8;
        lane += 1;
    }
    indices
}

/// The 1-D transform of `jfdctint.c` from the sums (`$t0` to `$t3`) and
/// differences (`$t7` to `$t4`) of the mirrored inputs, without its final
/// shifts: outputs 0 and 4, and the 32-bit halves of the other six.
///
/// `jfdctint.c` saves multiplications by sharing intermediate sums. Multiplied
/// out, every output of the odd part is a sum of four products, which are
/// four instructions. All of it is exact before the final shifts, so both
/// forms give the same numbers.
///
/// A macro: as a function that is used twice it would not be inlined, and
/// fourteen vectors would go through memory.
macro_rules! transform {
    ($t0:ident $t1:ident $t2:ident $t3:ident $t4:ident $t5:ident $t6:ident $t7:ident,
     $c0:ident $c1:ident $c2:ident $c3:ident =>
     $o0:ident $o1:ident $o2:ident $o3:ident $o4:ident $o5:ident $o6:ident $o7:ident) => {
        let (t10, t13): (int16x8_t, int16x8_t) = (vaddq_s16($t0, $t3), vsubq_s16($t0, $t3));
        let (t11, t12): (int16x8_t, int16x8_t) = (vaddq_s16($t1, $t2), vsubq_s16($t1, $t2));
        let $o0: int16x8_t = vaddq_s16(t10, t11);
        let $o4: int16x8_t = vsubq_s16(t10, t11);
        let $o2 = (
            products!(vmull_lane_s16 vmlal_lane_s16 vget_low_s16, t13 $c0 1, t12 $c0 0),
            products!(vmull_high_lane_s16 vmlal_high_lane_s16 same, t13 $c0 1, t12 $c0 0),
        );
        let $o6 = (
            products!(vmull_lane_s16 vmlal_lane_s16 vget_low_s16, t12 $c0 2, t13 $c0 0),
            products!(vmull_high_lane_s16 vmlal_high_lane_s16 same, t12 $c0 2, t13 $c0 0),
        );
        let $o1 = (
            products!(vmull_lane_s16 vmlal_lane_s16 vget_low_s16,
                $t4 $c1 0, $t5 $c1 1, $t6 $c1 2, $t7 $c1 3),
            products!(vmull_high_lane_s16 vmlal_high_lane_s16 same,
                $t4 $c1 0, $t5 $c1 1, $t6 $c1 2, $t7 $c1 3),
        );
        let $o3 = (
            products!(vmull_lane_s16 vmlal_lane_s16 vget_low_s16,
                $t4 $c2 0, $t5 $c2 1, $t6 $c2 2, $t7 $c1 2),
            products!(vmull_high_lane_s16 vmlal_high_lane_s16 same,
                $t4 $c2 0, $t5 $c2 1, $t6 $c2 2, $t7 $c1 2),
        );
        let $o5 = (
            products!(vmull_lane_s16 vmlal_lane_s16 vget_low_s16,
                $t4 $c1 2, $t5 $c3 0, $t6 $c2 1, $t7 $c1 1),
            products!(vmull_high_lane_s16 vmlal_high_lane_s16 same,
                $t4 $c1 2, $t5 $c3 0, $t6 $c2 1, $t7 $c1 1),
        );
        let $o7 = (
            products!(vmull_lane_s16 vmlal_lane_s16 vget_low_s16,
                $t4 $c3 1, $t5 $c1 2, $t6 $c2 0, $t7 $c1 0),
            products!(vmull_high_lane_s16 vmlal_high_lane_s16 same,
                $t4 $c3 1, $t5 $c1 2, $t6 $c2 0, $t7 $c1 0),
        );
    };
}

/// A sum of products `value * factors[lane]`, 32 bits wide.
macro_rules! products {
    ($first:ident $next:ident $half:ident,
     $x:ident $c:ident $lane:literal $(, $xn:ident $cn:ident $lane_n:literal)+) => {{
        let sum: int32x4_t = $first::<$lane>($half($x), $c);
        $(let sum: int32x4_t = $next::<$lane_n>(sum, $half($xn), $cn);)+
        sum
    }};
}

#[inline(always)]
fn same(x: int16x8_t) -> int16x8_t {
    x
}

#[target_feature(enable = "neon")]
#[inline]
fn interleave(a: uint8x8_t, b: uint8x8_t) -> uint8x16_t {
    let pair: uint8x8x2_t = vzip_u8(a, b);
    vcombine_u8(pair.0, pair.1)
}

/// Two halves of eight 32-bit values, descaled to 16 bits.
#[target_feature(enable = "neon")]
#[inline]
fn narrow<const SHIFT: i32>(low: int32x4_t, high: int32x4_t) -> int16x8_t {
    vrshrn_high_n_s32::<SHIFT>(vrshrn_n_s32::<SHIFT>(low), high)
}

/// Transpose the two 4x4 matrices in the halves of `a`, `b`, `c` and `d`.
#[target_feature(enable = "neon")]
#[inline]
fn transpose_halves(a: int16x8_t, b: int16x8_t, c: int16x8_t, d: int16x8_t) -> [int16x8_t; 4] {
    let (even, odd): (int16x8_t, int16x8_t) = (vtrn1q_s16(a, b), vtrn2q_s16(a, b));
    let (even_2, odd_2): (int16x8_t, int16x8_t) = (vtrn1q_s16(c, d), vtrn2q_s16(c, d));
    let words = |x: int16x8_t| vreinterpretq_s32_s16(x);
    let back = |x: int32x4_t| vreinterpretq_s16_s32(x);
    [
        back(vtrn1q_s32(words(even), words(even_2))),
        back(vtrn1q_s32(words(odd), words(odd_2))),
        back(vtrn2q_s32(words(even), words(even_2))),
        back(vtrn2q_s32(words(odd), words(odd_2))),
    ]
}

/// One row of eight samples at `from`: the samples themselves, or the averages
/// of `H` by `V` samples with the alternating rounding of `jcsample.c`.
///
/// # Safety
///
/// `8 * H` samples must be readable at `from + k * stride` for all `k < V`.
#[target_feature(enable = "neon")]
#[inline]
unsafe fn sample_row<const H: usize, const V: usize>(from: *const u8, stride: usize) -> uint8x8_t {
    // SAFETY: the caller vouches for exactly these reads.
    unsafe {
        match (H, V) {
            (1, 1) => vld1_u8(from),
            (2, 1) => {
                let bias: uint16x8_t = vreinterpretq_u16_u32(vdupq_n_u32(0x0001_0000));
                vshrn_n_u16::<1>(vpadalq_u8(bias, vld1q_u8(from)))
            }
            (2, 2) => {
                let bias: uint16x8_t = vreinterpretq_u16_u32(vdupq_n_u32(0x0002_0001));
                let sum: uint16x8_t = vpadalq_u8(bias, vld1q_u8(from));
                vshrn_n_u16::<2>(vpadalq_u8(sum, vld1q_u8(from.add(stride))))
            }
            _ => unreachable!(),
        }
    }
}

/// Transform and quantize the block whose top left sample is the first of
/// `samples`, and stage it: see `scalar_stage_block` for `first`, `staged`,
/// `places` and the result. The DC place holds the coefficient, not yet its
/// difference.
///
/// `H` and `V` say how many samples are averaged into one: 1 by 1, 2 by 1 or
/// 2 by 2. `bias` is added to every staged value.
///
/// # Panics
///
/// If `samples` does not reach to the end of the block's last row.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "neon")]
pub(crate) fn neon_stage_samples<const H: usize, const V: usize>(
    samples: &[u8],
    stride: usize,
    quant: &StagingQuant,
    constants: &Constants,
    bias: i16,
    first: u16,
    staged: &mut [i16; STRIDE],
    places: &mut [u8; 2 * PLACE_ROOM],
) -> usize {
    let last_row: usize = stride
        .checked_mul(8 * V - 1)
        .expect("the plane's size fits in usize");
    assert!(last_row < samples.len() && samples.len() - last_row >= 8 * H);
    let from: *const u8 = samples.as_ptr();
    // SAFETY: row `k` of eight reads `8 * H` samples from each of the lines
    // `k * V .. k * V + V`, and the last of them ends within `samples`.
    let row = |k: usize| unsafe { sample_row::<H, V>(from.add(k * V * stride), stride) };

    // Transpose the samples while they are bytes. In the end each register
    // holds two columns: 0|1, 2|3, 4|5, 6|7.
    let (a, b): (uint8x16_t, uint8x16_t) = (interleave(row(0), row(4)), interleave(row(1), row(5)));
    let (c, d): (uint8x16_t, uint8x16_t) = (interleave(row(2), row(6)), interleave(row(3), row(7)));
    let (ac_0, ac_1): (uint8x16_t, uint8x16_t) = (vzip1q_u8(a, c), vzip2q_u8(a, c));
    let (bd_0, bd_1): (uint8x16_t, uint8x16_t) = (vzip1q_u8(b, d), vzip2q_u8(b, d));
    let (x01, x23): (uint8x16_t, uint8x16_t) = (vzip1q_u8(ac_0, bd_0), vzip2q_u8(ac_0, bd_0));
    let (x45, x67): (uint8x16_t, uint8x16_t) = (vzip1q_u8(ac_1, bd_1), vzip2q_u8(ac_1, bd_1));
    let (x54, x76): (uint8x16_t, uint8x16_t) = (vextq_u8::<8>(x45, x45), vextq_u8::<8>(x67, x67));

    // The first butterflies widen. The level shift of 128 only changes output
    // 0, where it is made up for below.
    let signed = |x: uint16x8_t| vreinterpretq_s16_u16(x);
    let t0: int16x8_t = signed(vaddl_u8(vget_low_u8(x01), vget_low_u8(x76)));
    let t7: int16x8_t = signed(vsubl_u8(vget_low_u8(x01), vget_low_u8(x76)));
    let t1: int16x8_t = signed(vaddl_high_u8(x01, x76));
    let t6: int16x8_t = signed(vsubl_high_u8(x01, x76));
    let t2: int16x8_t = signed(vaddl_u8(vget_low_u8(x23), vget_low_u8(x54)));
    let t5: int16x8_t = signed(vsubl_u8(vget_low_u8(x23), vget_low_u8(x54)));
    let t3: int16x8_t = signed(vaddl_high_u8(x23, x54));
    let t4: int16x8_t = signed(vsubl_high_u8(x23, x54));

    let factors: [int16x8_t; 2] = [load(&constants.dct[0]), load(&constants.dct[1])];
    let (c0, c1): (int16x4_t, int16x4_t) = (vget_low_s16(factors[0]), vget_high_s16(factors[0]));
    let (c2, c3): (int16x4_t, int16x4_t) = (vget_low_s16(factors[1]), vget_high_s16(factors[1]));

    // Pass 1: rows. Descaled by 11 bits, so two fractional bits are left.
    // The outputs are paired in a way that does the first step of the
    // transpose: `p` holds output `k` in its low and `k + 4` in its high half.
    transform!(t0 t1 t2 t3 t4 t5 t6 t7, c0 c1 c2 c3 => o0 o1 o2 o3 o4 o5 o6 o7);
    let out0: int16x8_t = vsubq_s16(vshlq_n_s16::<2>(o0), vdupq_n_s16(8 * 128 * 4));
    let out4: int16x8_t = vshlq_n_s16::<2>(o4);
    let doubles = |x: int16x8_t| vreinterpretq_s64_s16(x);
    let p0: (int16x8_t, int16x8_t) = (
        vreinterpretq_s16_s64(vzip1q_s64(doubles(out0), doubles(out4))),
        vreinterpretq_s16_s64(vzip2q_s64(doubles(out0), doubles(out4))),
    );
    let [r0, r1, r2, r3] = transpose_halves(
        p0.0,
        narrow::<11>(o1.0, o5.0),
        narrow::<11>(o2.0, o6.0),
        narrow::<11>(o3.0, o7.0),
    );
    let [r4, r5, r6, r7] = transpose_halves(
        p0.1,
        narrow::<11>(o1.1, o5.1),
        narrow::<11>(o2.1, o6.1),
        narrow::<11>(o3.1, o7.1),
    );

    // Pass 2: columns. Removes the two fractional bits.
    let (t0, t7): (int16x8_t, int16x8_t) = (vaddq_s16(r0, r7), vsubq_s16(r0, r7));
    let (t1, t6): (int16x8_t, int16x8_t) = (vaddq_s16(r1, r6), vsubq_s16(r1, r6));
    let (t2, t5): (int16x8_t, int16x8_t) = (vaddq_s16(r2, r5), vsubq_s16(r2, r5));
    let (t3, t4): (int16x8_t, int16x8_t) = (vaddq_s16(r3, r4), vsubq_s16(r3, r4));
    transform!(t0 t1 t2 t3 t4 t5 t6 t7, c0 c1 c2 c3 => o0 o1 o2 o3 o4 o5 o6 o7);

    let quantize = |x: int16x8_t, k: usize| {
        let row: &QuantRow = &quant.rows[k];
        let (add, reciprocal, shift): (int16x8_t, int16x8_t, int16x8_t) =
            (load(&row.add), load(&row.reciprocal), load(&row.shift));
        let x: int16x8_t = vsraq_n_s16::<15>(x, x);
        let v: int16x8_t = vaddq_s16(vaddq_s16(x, x), add);
        vshlq_s16(vqdmulhq_s16(v, reciprocal), shift)
    };
    let bytes = |x: int16x8_t| vreinterpretq_u8_s16(x);
    let upper: uint8x16x4_t = uint8x16x4_t(
        bytes(quantize(vrshrq_n_s16::<2>(o0), 0)),
        bytes(quantize(narrow::<15>(o1.0, o1.1), 1)),
        bytes(quantize(narrow::<15>(o2.0, o2.1), 2)),
        bytes(quantize(narrow::<15>(o3.0, o3.1), 3)),
    );
    let lower: uint8x16x4_t = uint8x16x4_t(
        bytes(quantize(vrshrq_n_s16::<2>(o4), 4)),
        bytes(quantize(narrow::<15>(o5.0, o5.1), 5)),
        bytes(quantize(narrow::<15>(o6.0, o6.1), 6)),
        bytes(quantize(narrow::<15>(o7.0, o7.1), 7)),
    );

    let index = |k: usize| load_bytes(&constants.zigzag[k]);
    let coefficients = |x: uint8x16_t| vreinterpretq_s16_u8(x);
    let zigzag: [int16x8_t; 8] = [
        coefficients(vqtbl4q_u8(upper, index(0))),
        vcopyq_laneq_s16::<2, 0>(
            coefficients(vqtbl4q_u8(upper, index(1))),
            coefficients(lower.0),
        ),
        coefficients(vqtbx4q_u8(vqtbl4q_u8(upper, index(2)), lower, index(3))),
        coefficients(vqtbl4q_u8(upper, index(4))),
        coefficients(vqtbl4q_u8(lower, index(5))),
        coefficients(vqtbx4q_u8(vqtbl4q_u8(upper, index(6)), lower, index(7))),
        vcopyq_laneq_s16::<5, 7>(
            coefficients(vqtbl4q_u8(lower, index(8))),
            coefficients(upper.3),
        ),
        coefficients(vqtbl4q_u8(lower, index(9))),
    ];
    stage(zigzag, constants, bias, first, staged, places)
}

/// NEON twin of `scalar_stage_block`, which has the contract.
#[target_feature(enable = "neon")]
pub(crate) fn neon_stage_block(
    coeffs: &[i16; 64],
    constants: &Constants,
    bias: i16,
    first: u16,
    staged: &mut [i16; STRIDE],
    places: &mut [u8; 2 * PLACE_ROOM],
) -> usize {
    let row = |k: usize| {
        let row: &[i16; 8] = coeffs[8 * k..8 * k + 8].try_into().expect("a row");
        load(row)
    };
    let rows: [int16x8_t; 8] = [
        row(0),
        row(1),
        row(2),
        row(3),
        row(4),
        row(5),
        row(6),
        row(7),
    ];
    stage(rows, constants, bias, first, staged, places)
}

/// Store the rows with `bias` added, and list the places of the DC
/// coefficient, of the non-zero AC coefficients and of "end of block".
///
/// Lists without a branch: every byte of the map of non-zero coefficients
/// selects eight candidate places, all eight are stored, and the next byte's
/// store begins behind those that were set.
#[target_feature(enable = "neon")]
#[inline]
fn stage(
    rows: [int16x8_t; 8],
    constants: &Constants,
    bias: i16,
    first: u16,
    staged: &mut [i16; STRIDE],
    places: &mut [u8; 2 * PLACE_ROOM],
) -> usize {
    let bias_row: int16x8_t = vdupq_n_s16(bias);
    for (k, &row) in rows.iter().enumerate() {
        let to: &mut [i16; 8] = (&mut staged[8 * k..8 * k + 8]).try_into().expect("a row");
        store(to, vaddq_s16(row, bias_row));
    }

    let weights: uint8x16_t = load_bytes(&constants.weights);
    let set = |a: int16x8_t, b: int16x8_t| {
        let zero: uint8x16_t = vuzp1q_u8(
            vreinterpretq_u8_u16(vceqzq_s16(a)),
            vreinterpretq_u8_u16(vceqzq_s16(b)),
        );
        vbicq_u8(weights, zero)
    };
    let set: uint8x16_t = vpaddq_u8(
        vpaddq_u8(set(rows[0], rows[1]), set(rows[2], rows[3])),
        vpaddq_u8(set(rows[4], rows[5]), set(rows[6], rows[7])),
    );
    // The DC difference has a code whatever its value.
    let set: uint8x8_t = vorr_u8(vget_low_u8(vpaddq_u8(set, set)), vcreate_u8(1));
    let map: u64 = vget_lane_u64::<0>(vreinterpret_u64_u8(set));
    // Byte `k`: twice the number of bits set in the bytes 0..=k of the map, at
    // most 128, which is where the next byte's places begin.
    let ends: u64 =
        vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(set))).wrapping_mul(0x0202_0202_0202_0202);

    let eight: uint16x8_t = vdupq_n_u16(8);
    let mut base: uint16x8_t = vdupq_n_u16(first);
    let mut end: usize = 0;
    for k in 0..8 {
        let found: uint8x8_t = vcreate_u8(SET_BITS[(map >> (8 * k) & 255) as usize]);
        let to: &mut [u8; 16] = (&mut places[end..end + 16])
            .try_into()
            .expect("eight places");
        store_bytes(to, vreinterpretq_u8_u16(vaddw_u8(base, found)));
        base = vaddq_u16(base, eight);
        end = (ends >> (8 * k) & 255) as usize;
    }

    staged[64..68].fill(bias);
    places[end..end + 2].copy_from_slice(&(first + 64).to_le_bytes());
    end / 2 + 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::fdct::fdct_islow;
    use crate::encode::huffman_batch::scalar_stage_block;
    use crate::encode::quant::quantize_block;
    use crate::simd::simd_parity_tests::{random_plane_u8, Mulberry32};

    /// The quantizer's arithmetic equals exact division for every divisor that
    /// is taken and every output that the transform can have.
    #[test]
    fn every_divisor_and_input() {
        for step in 1..=StagingQuant::LARGEST / 8 {
            let divisor: i32 = 8 * step as i32;
            let (add, reciprocal, shift): (i16, i16, i16) = quant_step(divisor as u16);
            assert!(reciprocal >= 1 << 14);
            for x in -8200..=8200i32 {
                let v: i32 = 2 * (x + (x >> 31)) + add as i32;
                let v: i32 = i16::try_from(v).expect("fits in 16 bits").into();
                let quotient: i32 = (v * reciprocal as i32) >> 15 >> shift;
                let magnitude: i32 = (x.abs() + divisor / 2) / divisor;
                assert_eq!(quotient, magnitude * x.signum(), "{x} / {divisor}");
            }
        }
    }

    #[test]
    fn steps_that_do_not_fit_are_refused() {
        for divisor in [0, 4, 12, StagingQuant::LARGEST + 8, u16::MAX - 7] {
            let mut divisors: [u16; 64] = [8; 64];
            assert!(StagingQuant::new(&divisors).is_some());
            divisors[63] = divisor;
            assert!(StagingQuant::new(&divisors).is_none(), "{divisor}");
        }
    }

    /// What a staging function leaves behind.
    struct Staged {
        values: [i16; STRIDE],
        places: [u8; 2 * PLACE_ROOM],
        listed: usize,
    }

    impl Staged {
        fn by(stage: impl FnOnce(&mut [i16; STRIDE], &mut [u8; 2 * PLACE_ROOM]) -> usize) -> Self {
            let mut staged: Self = Self {
                values: [i16::MIN; STRIDE],
                places: [0xA5; 2 * PLACE_ROOM],
                listed: 0,
            };
            staged.listed = stage(&mut staged.values, &mut staged.places);
            staged
        }

        /// Equal where the coder reads: the block, "end of block" with the
        /// silent places, and the listed places.
        #[track_caller]
        fn assert_equals(&self, other: &Self, case: &str) {
            assert_eq!(self.values[..68], other.values[..68], "values, {case}");
            let end: usize = 2 * self.listed;
            assert_eq!(self.listed, other.listed, "number of places, {case}");
            assert_eq!(self.places[..end], other.places[..end], "places, {case}");
        }
    }

    #[test]
    fn quantized_blocks_are_staged_as_by_the_reference() {
        let mut random: Mulberry32 = Mulberry32::new(0x57A6_0001);
        for case in 0..20_000u32 {
            // From empty to full, in groups of all densities.
            let density: u16 = random.next_u16_range(0, 64);
            let mut block: [i16; 64] = [0; 64];
            for value in &mut block {
                if random.next_u16_range(0, 63) < density {
                    *value = random.next_u16_range(0, 2046) as i16 - 1023;
                }
            }
            let bias: i16 = if case % 2 == 0 { 0 } else { 8192 };
            let first: u16 = (case % 32) as u16 * STRIDE as u16;
            let want: Staged = Staged::by(|staged, places| {
                scalar_stage_block(&block, bias, first, staged, places)
            });
            let got: Staged = Staged::by(|staged, places| {
                // SAFETY: NEON is mandatory on AArch64.
                unsafe { neon_stage_block(&block, &Constants::new(), bias, first, staged, places) }
            });
            got.assert_equals(&want, &format!("block {case}"));
        }
    }

    /// Average, transform, quantize and stage in the plainest way.
    fn staged_by_the_reference<const H: usize, const V: usize>(
        samples: &[u8],
        stride: usize,
        divisors: &[u16; 64],
        bias: i16,
        first: u16,
    ) -> Staged {
        let mut block: [i16; 64] = [0; 64];
        for (place, value) in block.iter_mut().enumerate() {
            let (y, x): (usize, usize) = (place / 8, place % 8);
            let sum: u16 = (0..H * V)
                .map(|k| samples[(y * V + k / H) * stride + x * H + k % H] as u16)
                .sum();
            // `jcsample.c`: the rounding alternates from column to column.
            let average: u16 = match (H, V) {
                (1, 1) => sum,
                (2, 1) => (sum + (x as u16 & 1)) >> 1,
                (2, 2) => (sum + 1 + (x as u16 & 1)) >> 2,
                _ => unreachable!(),
            };
            *value = average as i16 - 128;
        }
        let mut transformed: [i32; 64] = [0; 64];
        fdct_islow(&block, &mut transformed);
        quantize_block(&transformed, divisors, &mut block);
        Staged::by(|staged, places| scalar_stage_block(&block, bias, first, staged, places))
    }

    #[track_caller]
    fn check_samples<const H: usize, const V: usize>(
        samples: &[u8],
        stride: usize,
        steps: &[u16; 64],
        case: &str,
    ) {
        let divisors: [u16; 64] = steps.map(|step| 8 * step);
        let quant: StagingQuant = StagingQuant::new(&divisors).expect("small steps");
        for (bias, first) in [(0, 0), (8192, 31 * STRIDE as u16)] {
            let got: Staged = Staged::by(|staged, places| {
                // SAFETY: NEON is mandatory on AArch64.
                unsafe {
                    neon_stage_samples::<H, V>(
                        samples,
                        stride,
                        &quant,
                        &Constants::new(),
                        bias,
                        first,
                        staged,
                        places,
                    )
                }
            });
            let want: Staged =
                staged_by_the_reference::<H, V>(samples, stride, &divisors, bias, first);
            got.assert_equals(&want, &format!("{H}x{V}, bias {bias}, {case}"));
        }
    }

    const STEPS: [u16; 10] = [1, 2, 3, 5, 10, 16, 40, 99, 255, 2000];

    fn random_samples<const H: usize, const V: usize>(seed: u32) {
        let mut random: Mulberry32 = Mulberry32::new(seed);
        for case in 0..4000usize {
            let stride: usize = 8 * H + [0, 1, 5, 40][case % 4];
            let mut samples: Vec<u8> = random_plane_u8(&mut random, (8 * V - 1) * stride + 8 * H);
            // Noise, then the same with less and less contrast, and extremes.
            match case % 8 {
                7 => samples
                    .iter_mut()
                    .for_each(|sample| *sample = if *sample < 128 { 0 } else { 255 }),
                contrast => samples
                    .iter_mut()
                    .for_each(|sample| *sample >>= contrast as u32),
            }
            let one: u16 = STEPS[case / 8 % STEPS.len()];
            let steps: [u16; 64] = core::array::from_fn(|_| {
                if case % 3 == 0 {
                    one
                } else {
                    STEPS[random.next_u16_range(0, STEPS.len() as u16 - 1) as usize]
                }
            });
            check_samples::<H, V>(&samples, stride, &steps, &format!("random case {case}"));
        }
    }

    /// Black and white where the basis function of each coefficient is
    /// negative and positive: nothing drives the transform further.
    fn extreme_samples<const H: usize, const V: usize>() {
        let positive = |x: usize, u: usize| !(9..24).contains(&((2 * x + 1) * u % 32));
        for coefficient in 0..64 {
            let (v, u): (usize, usize) = (coefficient / 8, coefficient % 8);
            for white in [true, false] {
                let samples: Vec<u8> = (0..64 * H * V)
                    .map(|k| {
                        let (y, x): (usize, usize) = (k / (8 * H) / V, k % (8 * H) / H);
                        let up: bool = positive(x, u) == positive(y, v);
                        if up == white {
                            255
                        } else {
                            0
                        }
                    })
                    .collect();
                for step in STEPS {
                    let case: String = format!("extreme of {coefficient}, step {step}");
                    check_samples::<H, V>(&samples, 8 * H, &[step; 64], &case);
                }
            }
        }
    }

    #[test]
    fn samples_are_staged_as_by_the_reference() {
        random_samples::<1, 1>(0x57A6_0002);
        random_samples::<2, 1>(0x57A6_0003);
        random_samples::<2, 2>(0x57A6_0004);
        extreme_samples::<1, 1>();
        extreme_samples::<2, 1>();
        extreme_samples::<2, 2>();
    }
}

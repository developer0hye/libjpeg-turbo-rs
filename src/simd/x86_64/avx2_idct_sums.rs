//! AVX2: the accurate integer inverse DCT ("islow") as plain sums of products.
//!
//! `jidctint.c` saves multiplications with butterflies of additions. `vpmaddwd`
//! gives a sum of two products for the price of one, which turns that around:
//! with the butterflies multiplied out, an output needs no more instructions,
//! and the chain of additions that each block had to wait for is gone. For
//! samples `n` and `7 - n` of a column or a row,
//!
//! ```text
//! even = w[n][0] c0 + w[n][4] c4 + w[n][2] c2 + w[n][6] c6
//! odd  = w[n][1] c1 + w[n][5] c5 + w[n][3] c3 + w[n][7] c7
//! x[n] = (even + odd + round) >> shift,  x[7 - n] = (even - odd + round) >> shift
//! ```
//!
//! Pass 1 has all columns in one register; pass 2 takes two rows per register,
//! where one shuffle broadcasts a pair of columns to the four samples that need
//! it. So there is no transposition, neither between the passes nor at the end.
//!
//! **Exactness.** The weights are sums of `jidctint.c`'s constants, so the
//! results are those of libjpeg-turbo's kernels as long as none of the 16-bit
//! sums that these take on the way wraps. [`cannot_wrap`] tells; for the other
//! blocks, those of damaged files and a few of full contrast that were coarsely
//! quantized, [`transform`] returns `false` and the port of `jidctint-avx2.asm`
//! runs, which wraps as C's does.
//!
//! Prior art: lamelle-jpeg (<https://github.com/AzAvalon/lamelle-jpeg>) and Bun's
//! JPEG decoder (<https://github.com/oven-sh/bun/pull/49024>) multiply the
//! butterflies out and take pass 2 row by row in this way; the separate form for
//! blocks whose coefficients lie in the first four rows and columns was measured
//! for libjpeg-turbo by AzHicham
//! (<https://github.com/libjpeg-turbo/libjpeg-turbo/issues/953>). Written anew
//! here, with a guard that makes it exact for every input.

use super::ymm::{self, Table};
use core::arch::x86_64::*;

/// `w[n][k]`: the weight of coefficient `k` for sample `n`, times 2^13.
const WEIGHTS: [[i16; 8]; 4] = [
    [8192, 11363, 10703, 9633, 8192, 6437, 4433, 2260],
    [8192, 9633, 4433, -2259, -8192, -11362, -10704, -6436],
    [8192, 6437, -4433, -11362, -8192, 2261, 10704, 9633],
    [8192, 2260, -10703, -6436, 8192, 9633, -4433, -11363],
];

/// Fractional bits that pass 1 keeps, and the shifts of the two passes.
const PASS1_BITS: i32 = 2;
const SHIFT_1: i32 = 13 - PASS1_BITS;
const SHIFT_2: i32 = 13 + PASS1_BITS + 3;

/// Added to the sums of pass 1: its rounding and, in column 0, what makes pass 2
/// add its rounding and the level shift of 128 to every sample, because the
/// weight of column 0 is 2^13 for all of them.
const ROUND: i32 = 1 << (SHIFT_1 - 1);
const ROUND_0: i32 = ROUND + (((128 << (PASS1_BITS + 3)) + (1 << (PASS1_BITS + 2))) << SHIFT_1);

/// The largest sum of a column's magnitudes for which no 16-bit sum can wrap:
/// an output of pass 1 is then at most `2952 * 11363 / 2^11 + 1/2 < 2^14`.
const MOST: i16 = 2952;
const _: () = assert!((MOST as i32 * 11363 + ROUND) >> SHIFT_1 < 1 << 14);

/// Two weights as a lane of 32 bits.
const fn pair(n: usize, a: usize, b: usize) -> i32 {
    (WEIGHTS[n][a] as u16 as u32 | (WEIGHTS[n][b] as u16 as u32) << 16) as i32
}

/// The weights of columns `a` and `b` for samples 0 to 3, twice.
#[inline]
#[target_feature(enable = "avx2")]
fn weights(a: usize, b: usize) -> __m256i {
    let [w0, w1, w2, w3]: [i32; 4] = [pair(0, a, b), pair(1, a, b), pair(2, a, b), pair(3, a, b)];
    _mm256_setr_epi32(w0, w1, w2, w3, w0, w1, w2, w3)
}

/// `vpshufb` table: words `a` and `b` of each half, four times.
const fn broadcast(a: u8, b: u8) -> Table {
    let mut table: [u8; 32] = [0; 32];
    let mut i: usize = 0;
    while i < 32 {
        let word: u8 = if i % 4 < 2 { a } else { b };
        table[i] = 2 * word + (i % 2) as u8;
        i += 1;
    }
    Table(table)
}
static WORDS_0_2: Table = broadcast(0, 2);
static WORDS_4_6: Table = broadcast(4, 6);
static WORDS_1_3: Table = broadcast(1, 3);
static WORDS_5_7: Table = broadcast(5, 7);

/// Bytes of two rows whose samples are in the order 0, 1, 2, 3, 7, 6, 5, 4, to
/// their places.
static IN_ORDER: Table = {
    let mut table: [u8; 32] = [0; 32];
    let mut i: usize = 0;
    while i < 32 {
        let n: usize = i % 8;
        table[i] = (i % 16 - n + if n < 4 { n } else { 11 - n }) as u8;
        i += 1;
    }
    Table(table)
};

/// `(even + odd) >> SHIFT` and `(even - odd) >> SHIFT` as words, in the lower and
/// the upper quarter of each half.
#[inline]
#[target_feature(enable = "avx2")]
fn both_ends<const SHIFT: i32>(even: __m256i, odd: __m256i) -> __m256i {
    ymm::pack_dwords(
        _mm256_srai_epi32::<SHIFT>(_mm256_add_epi32(even, odd)),
        _mm256_srai_epi32::<SHIFT>(_mm256_sub_epi32(even, odd)),
    )
}

/// Pass 2 of a row in each half: its samples 0, 1, 2, 3, 7, 6, 5, 4.
#[inline]
#[target_feature(enable = "avx2")]
fn rows(v: __m256i) -> __m256i {
    let products = |words: &'static Table, a: usize, b: usize| {
        _mm256_madd_epi16(ymm::shuffle_bytes(v, words), weights(a, b))
    };
    let even: __m256i = _mm256_add_epi32(products(&WORDS_0_2, 0, 2), products(&WORDS_4_6, 4, 6));
    let odd: __m256i = _mm256_add_epi32(products(&WORDS_1_3, 1, 3), products(&WORDS_5_7, 5, 7));
    both_ends::<SHIFT_2>(even, odd)
}

/// [`rows`] where only columns 0 to 3 are not zero: they are the first four words
/// of each half, or the last four with the other two tables.
#[inline]
#[target_feature(enable = "avx2")]
fn half_rows(v: __m256i, words_0_2: &'static Table, words_1_3: &'static Table) -> __m256i {
    both_ends::<SHIFT_2>(
        _mm256_madd_epi16(ymm::shuffle_bytes(v, words_0_2), weights(0, 2)),
        _mm256_madd_epi16(ymm::shuffle_bytes(v, words_1_3), weights(1, 3)),
    )
}

/// Whether the magnitudes in every lane of 32 bits, over all registers, add up to
/// at most [`MOST`]. A lane holds the coefficients of a column.
#[inline]
#[target_feature(enable = "avx2")]
fn cannot_wrap([a, b, c, d]: [__m256i; 4]) -> bool {
    let ab: __m256i = _mm256_adds_epu16(_mm256_abs_epi16(a), _mm256_abs_epi16(b));
    let cd: __m256i = _mm256_adds_epu16(_mm256_abs_epi16(c), _mm256_abs_epi16(d));
    let sum: __m256i = _mm256_adds_epu16(ab, cd);
    let sum: __m256i = _mm256_adds_epu16(sum, _mm256_srli_epi32::<16>(sum));
    let excess: __m256i = _mm256_subs_epu16(sum, _mm256_set1_epi16(MOST));
    _mm256_testz_si256(excess, excess) != 0
}

/// The eight rows of samples that a block has in a plane.
#[derive(Clone, Copy)]
pub(super) struct BlockRows {
    first: *mut u8,
    stride: usize,
}

impl BlockRows {
    /// # Safety
    ///
    /// As long as the value is in use, `first` must be valid for writes of 8
    /// bytes at every multiple of `stride` from 0 to `7 * stride`.
    #[inline]
    pub(super) unsafe fn new(first: *mut u8, stride: usize) -> Self {
        Self { first, stride }
    }

    /// Stores the lower 8 bytes of `v` in row `y0` and the upper ones in `y1`.
    #[inline]
    pub(super) fn store(self, v: __m128i, [y0, y1]: [usize; 2]) {
        let row = |y: usize| self.first.wrapping_add(y % 8 * self.stride);
        // SAFETY: SSE2 is baseline on x86-64. `% 8` leaves one of the eight rows
        // that whoever made the value vouched for. Neither store asks for
        // alignment; `_mm_storeh_pd` would, as it assigns to an `f64` in place.
        // Both types of the transmute are 16 bytes, and all bits are valid.
        unsafe {
            _mm_storel_epi64(row(y0).cast(), v);
            // By index: from a pattern or a shuffle LLVM makes an instruction
            // more for some of the rows.
            let halves: [f64; 2] = core::mem::transmute(v);
            row(y1).cast::<f64>().write_unaligned(halves[1]);
        }
    }
}

/// Stores the rows of samples in the halves of `v`, which are in the order 0,
/// 1, 2, 3, 7, 6, 5, 4.
#[inline]
#[target_feature(enable = "avx2")]
fn store_rows(v: __m256i, to: BlockRows, lower: [usize; 2], upper: [usize; 2]) {
    let v: __m256i = ymm::shuffle_bytes(v, &IN_ORDER);
    to.store(_mm256_castsi256_si128(v), lower);
    to.store(_mm256_extracti128_si256::<1>(v), upper);
}

/// Dequantizes and transforms a block, both in natural order, and stores its
/// samples, or returns `false` without storing if a 16-bit sum of
/// `jidctint-avx2.asm` might wrap.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn transform(coeffs: &[i16; 64], quant: &[u16; 64], to: BlockRows) -> bool {
    let c01: __m256i = ymm::load_words::<0, 64>(coeffs);
    let c23: __m256i = ymm::load_words::<16, 64>(coeffs);
    let c45: __m256i = ymm::load_words::<32, 64>(coeffs);
    let c67: __m256i = ymm::load_words::<48, 64>(coeffs);
    // Products of 16 bits, as in C.
    let r01: __m256i = _mm256_mullo_epi16(c01, ymm::load_steps::<0, 64>(quant));
    let r23: __m256i = _mm256_mullo_epi16(c23, ymm::load_steps::<16, 64>(quant));

    let bottom: __m256i = _mm256_or_si256(c45, c67);
    if _mm256_testz_si256(bottom, bottom) != 0 {
        let row_1: __m256i = _mm256_blend_epi32::<0x0F>(c01, _mm256_setzero_si256());
        let below: __m256i = _mm256_or_si256(c23, row_1);
        if _mm256_testz_si256(below, below) != 0 {
            return one_row(_mm256_castsi256_si128(r01), to);
        }
        let columns_4_to_7: __m256i = _mm256_setr_epi64x(0, -1, 0, -1);
        if _mm256_testz_si256(_mm256_or_si256(c01, c23), columns_4_to_7) != 0 {
            return corner(ymm::low_words(r01, r23), to);
        }
    }
    let r45: __m256i = _mm256_mullo_epi16(c45, ymm::load_steps::<32, 64>(quant));
    let r67: __m256i = _mm256_mullo_epi16(c67, ymm::load_steps::<48, 64>(quant));
    // Pairs of rows, a column in each lane of 32 bits.
    let (a, b) = (ymm::low_words(r01, r45), ymm::high_words(r01, r45));
    let (c, d) = (ymm::low_words(r23, r67), ymm::high_words(r23, r67));
    let (p04, p15) = (ymm::lower_halves(a, b), ymm::upper_halves(a, b));
    let (p26, p37) = (ymm::lower_halves(c, d), ymm::upper_halves(c, d));
    if !cannot_wrap([p04, p15, p26, p37]) {
        return false;
    }

    let products = |v: __m256i, n: usize, a: usize, b: usize| {
        _mm256_madd_epi16(v, _mm256_set1_epi32(pair(n, a, b)))
    };
    let round: __m256i =
        _mm256_setr_epi32(ROUND_0, ROUND, ROUND, ROUND, ROUND, ROUND, ROUND, ROUND);
    let sum_04: __m256i = _mm256_add_epi32(products(p04, 0, 0, 4), round);
    let difference_04: __m256i = _mm256_add_epi32(products(p04, 1, 0, 4), round);
    let (even_26, even_62) = (products(p26, 0, 2, 6), products(p26, 1, 2, 6));
    // Rows `n` and `7 - n`: pass 1, then pass 2.
    let two_rows = |even: __m256i, n: usize| {
        let odd: __m256i = _mm256_add_epi32(products(p15, n, 1, 5), products(p37, n, 3, 7));
        rows(ymm::swap_middle_quarters(both_ends::<SHIFT_1>(even, odd)))
    };
    let rows_0_7: __m256i = two_rows(_mm256_add_epi32(sum_04, even_26), 0);
    let rows_1_6: __m256i = two_rows(_mm256_add_epi32(difference_04, even_62), 1);
    let rows_2_5: __m256i = two_rows(_mm256_sub_epi32(difference_04, even_62), 2);
    let rows_3_4: __m256i = two_rows(_mm256_sub_epi32(sum_04, even_26), 3);
    let (first, second) = (
        ymm::pack_words_unsigned(rows_0_7, rows_1_6),
        ymm::pack_words_unsigned(rows_2_5, rows_3_4),
    );
    store_rows(first, to, [0, 1], [7, 6]);
    store_rows(second, to, [2, 3], [5, 4]);
    true
}

/// A block whose coefficients lie in rows and columns 0 to 3. `v` holds them
/// dequantized: rows 0 and 2 interleaved, then rows 1 and 3.
#[inline]
#[target_feature(enable = "avx2")]
fn corner(v: __m256i, to: BlockRows) -> bool {
    let (p02, p13) = (ymm::lower_half_twice(v), ymm::upper_half_twice(v));
    let zero: __m256i = _mm256_setzero_si256();
    if !cannot_wrap([p02, p13, zero, zero]) {
        return false;
    }
    let round: __m256i =
        _mm256_setr_epi32(ROUND_0, ROUND, ROUND, ROUND, ROUND_0, ROUND, ROUND, ROUND);
    // Rows n, 7 - n and n + 1, 6 - n: pass 1, four columns of each.
    let four_rows = |n: usize| {
        let products = |v: __m256i, a: usize, b: usize| {
            let (w0, w1) = (pair(n, a, b), pair(n + 1, a, b));
            _mm256_madd_epi16(v, _mm256_setr_epi32(w0, w0, w0, w0, w1, w1, w1, w1))
        };
        both_ends::<SHIFT_1>(
            _mm256_add_epi32(products(p02, 0, 2), round),
            products(p13, 1, 3),
        )
    };
    let (rows_0_7_1_6, rows_2_5_3_4) = (four_rows(0), four_rows(2));
    let rows_0_1: __m256i = half_rows(rows_0_7_1_6, &WORDS_0_2, &WORDS_1_3);
    let rows_7_6: __m256i = half_rows(rows_0_7_1_6, &WORDS_4_6, &WORDS_5_7);
    let rows_2_3: __m256i = half_rows(rows_2_5_3_4, &WORDS_0_2, &WORDS_1_3);
    let rows_5_4: __m256i = half_rows(rows_2_5_3_4, &WORDS_4_6, &WORDS_5_7);
    let (first, second) = (
        ymm::pack_words_unsigned(rows_0_1, rows_2_3),
        ymm::pack_words_unsigned(rows_7_6, rows_5_4),
    );
    store_rows(first, to, [0, 2], [1, 3]);
    store_rows(second, to, [7, 5], [6, 4]);
    true
}

/// A block whose coefficients lie in row 0; `row` holds them dequantized.
///
/// Pass 1 only shifts here, and all rows of samples are the same.
#[inline]
#[target_feature(enable = "avx2")]
fn one_row(row: __m128i, to: BlockRows) -> bool {
    let zero: __m256i = _mm256_setzero_si256();
    let wide: __m256i = _mm256_zextsi128_si256(row);
    // The lanes hold two columns here, half of what the sums of pass 2 take.
    if !cannot_wrap([wide, zero, zero, zero]) {
        return false;
    }
    let samples: __m128i = if _mm_testz_si128(row, _mm_setr_epi16(0, -1, -1, -1, -1, -1, -1, -1))
        != 0
    {
        let dc: i32 = i32::from(_mm_extract_epi16::<0>(row) as i16);
        // Pass 1 multiplies by 4 and pass 2 divides by 2^5.
        _mm_set1_epi8(((((dc << PASS1_BITS) + 16) >> 5) + 128).clamp(0, 255) as i8)
    } else {
        let round: __m256i = _mm256_blend_epi32::<1>(zero, _mm256_set1_epi32(ROUND_0 >> SHIFT_1));
        let row: __m256i = _mm256_add_epi16(_mm256_slli_epi16::<PASS1_BITS>(wide), round);
        let samples: __m256i = rows(row);
        let samples: __m256i = ymm::pack_words_unsigned(samples, samples);
        _mm256_castsi256_si128(ymm::shuffle_bytes(samples, &IN_ORDER))
    };
    let samples: __m128i = _mm_unpacklo_epi64(samples, samples);
    for y in [0, 2, 4, 6] {
        to.store(samples, [y, y + 1]);
    }
    true
}

#[cfg(test)]
mod tests {
    use crate::simd::simd_parity_tests::Mulberry32;

    /// One pass of `jidctint-avx2.asm` on a column or a row, in scalar code:
    /// sums of coefficients wrap in 16 bits, products and their sums are 32 bits
    /// wide, and the result saturates to 16 bits.
    fn pass(x: [i16; 8], shift: u32) -> [i16; 8] {
        let products = |a: i16, by_a: i32, b: i16, by_b: i32| {
            (i32::from(a) * by_a).wrapping_add(i32::from(b) * by_b)
        };
        let shifted = |sum: i16| i32::from(sum) << 13;
        let (t0, t1) = (
            shifted(x[0].wrapping_add(x[4])),
            shifted(x[0].wrapping_sub(x[4])),
        );
        let t2: i32 = products(x[2], 4433, x[6], 4433 - 15137);
        let t3: i32 = products(x[2], 4433 + 6270, x[6], 4433);
        let even: [i32; 4] = [
            t0.wrapping_add(t3),
            t1.wrapping_add(t2),
            t1.wrapping_sub(t2),
            t0.wrapping_sub(t3),
        ];
        let (z3, z4) = (x[7].wrapping_add(x[3]), x[5].wrapping_add(x[1]));
        let z3_z4: i32 = products(z3, 9633 - 16069, z4, 9633);
        let z4_z3: i32 = products(z3, 9633, z4, 9633 - 3196);
        let odd: [i32; 4] = [
            products(x[7], -7373, x[1], 12299 - 7373).wrapping_add(z4_z3),
            products(x[5], -20995, x[3], 25172 - 20995).wrapping_add(z3_z4),
            products(x[5], 16819 - 20995, x[3], -20995).wrapping_add(z4_z3),
            products(x[7], 2446 - 7373, x[1], -7373).wrapping_add(z3_z4),
        ];
        let descale = |sum: i32| {
            let rounded: i32 = sum.wrapping_add(1 << (shift - 1)) >> shift;
            rounded.clamp(-32768, 32767) as i16
        };
        core::array::from_fn(|i| {
            if i < 4 {
                descale(even[i].wrapping_add(odd[i]))
            } else {
                descale(even[7 - i].wrapping_sub(odd[7 - i]))
            }
        })
    }

    /// What libjpeg-turbo's AVX2 kernel makes of a block.
    fn as_in_c(coeffs: &[i16; 64], quant: &[u16; 64]) -> [u8; 64] {
        let mut v: [i16; 64] = core::array::from_fn(|i| coeffs[i].wrapping_mul(quant[i] as i16));
        if coeffs[8..].iter().all(|&c| c == 0) {
            let shifted: [i16; 8] = core::array::from_fn(|x| v[x] << 2);
            for row in v.chunks_exact_mut(8) {
                row.copy_from_slice(&shifted);
            }
        } else {
            for x in 0..8 {
                let column: [i16; 8] = pass(core::array::from_fn(|y| v[8 * y + x]), 11);
                for y in 0..8 {
                    v[8 * y + x] = column[y];
                }
            }
        }
        for row in v.chunks_exact_mut(8) {
            let samples: [i16; 8] = pass(core::array::from_fn(|x| row[x]), 18);
            row.copy_from_slice(&samples);
        }
        v.map(|sample| (sample.clamp(-128, 127) + 128) as u8)
    }

    /// Whether the kernel of this module takes the block, and what the
    /// transform makes of it.
    fn transformed(coeffs: &[i16; 64], quant: &[u16; 64]) -> (bool, [u8; 64]) {
        let mut samples: [u8; 64] = [0; 64];
        // SAFETY: the tests ask for AVX2 first; the array has eight rows of 8
        // bytes, and nothing else uses it until the call is over.
        let taken: bool = unsafe {
            let rows = super::BlockRows::new(samples.as_mut_ptr(), 8);
            super::transform(coeffs, quant, rows)
        };
        if !taken {
            assert_eq!(samples, [0; 64], "a refused block must not be stored");
        }
        super::super::avx2_idct::avx2_idct_islow(coeffs, quant, &mut samples);
        (taken, samples)
    }

    /// Blocks of every class and size of coefficients, most of which no encoder
    /// makes: the transform is C's kernel on all of them, whichever way it takes.
    #[test]
    fn blocks_transform_as_in_c() {
        if !crate::cpu_has!("avx2") {
            return;
        }
        type Inside = fn(usize, usize) -> bool;
        let classes: [Inside; 8] = [
            |_, _| true,
            |y, x| y < 4 && x < 4,
            |y, _| y < 4,
            |_, x| x < 4,
            |y, _| y == 0,
            |y, x| y + x == 0,
            |y, x| y + x < 4,
            |y, _| y == 0 || y == 7,
        ];
        let mut random = Mulberry32::new(0x1D_C7);
        let mut taken: [u32; 8] = [0; 8];
        let mut refused: [u32; 8] = [0; 8];
        for round in 0..160_000 {
            let class: usize = round % 8;
            let mut below = |n: u32| random.next_u32() % n;
            let steps: u32 = below(4);
            let mut quant: [u16; 64] = core::array::from_fn(|_| match steps {
                0 => 1,
                1 => 1 + below(255) as u16,
                2 => 1 + below(16) as u16,
                _ => below(65_536) as u16,
            });
            let (size, share): (u32, u32) = (below(4), 1 + below(8));
            let mut coefficient = || match size {
                0 => below(65_536) as i16,
                1 => below(2_047) as i16 - 1_023,
                2 => below(31) as i16 - 15,
                _ => [-32_768, -8_193, -8_192, -1, 1, 8_191, 16_384, 32_767][below(8) as usize],
            };
            let mut coeffs: [i16; 64] = [0; 64];
            for i in 0..64 {
                let (number, value): (i16, i16) = (coefficient() & 7, coefficient());
                if classes[class](i / 8, i % 8) && (number as u32) < share {
                    coeffs[i] = value;
                }
            }
            if below(8) == 0 {
                // A coefficient outside of the class, or one whose product
                // with its step is a multiple of 2^16.
                let i: usize = below(64) as usize;
                (coeffs[i], quant[i]) = [(1, 1), (256, 256)][below(2) as usize];
            }
            let (is_taken, samples) = transformed(&coeffs, &quant);
            assert_eq!(samples, as_in_c(&coeffs, &quant), "{coeffs:?} {quant:?}");
            let counts: &mut [u32; 8] = if is_taken { &mut taken } else { &mut refused };
            counts[class] += 1;
        }
        assert!(taken.iter().all(|&n| n > 2_000), "taken: {taken:?}");
        assert!(refused.iter().all(|&n| n > 2_000), "refused: {refused:?}");
    }

    /// At the limit of the sums: coefficients of row 1 have the largest weight,
    /// and pass 2 adds columns 0 and 4 in 16 bits first.
    #[test]
    fn blocks_at_the_limit_transform_as_in_c() {
        if !crate::cpu_has!("avx2") {
            return;
        }
        let ones: [u16; 64] = [1; 64];
        for size in 2_900..3_100 {
            for signs in 0..4 {
                for others in [[0, 0], [1, 0], [0, 1], [5, 12]] {
                    let mut coeffs: [i16; 64] = [0; 64];
                    coeffs[8] = if signs & 1 == 0 { size } else { -size };
                    coeffs[8 + 4] = if signs & 2 == 0 { size } else { -size };
                    coeffs[2] = others[0];
                    coeffs[16 + 4] = -others[1];
                    let (taken, samples) = transformed(&coeffs, &ones);
                    assert_eq!(samples, as_in_c(&coeffs, &ones), "{coeffs:?}");
                    assert_eq!(taken, size + others[1] <= 2_952, "{coeffs:?}");
                }
            }
        }
    }

    /// No block of 8-bit pixels has more than sqrt(8) * 1024 = 2896 in a column
    /// (Parseval), so with steps of 1 none takes the slow way. Rounding to
    /// coarse steps can pass the limit, but rarely does.
    #[test]
    fn blocks_of_pixels_are_taken() {
        if !crate::cpu_has!("avx2") {
            return;
        }
        let ones: [u16; 64] = [1; 64];
        for column in 0..8 {
            for signs in 0..256 {
                // The whole energy in one column, in equal parts.
                let mut coeffs: [i16; 64] = [0; 64];
                for row in 0..8 {
                    let size: i16 = 362;
                    coeffs[8 * row + column] = if signs >> row & 1 == 0 { size } else { -size };
                }
                let (taken, samples) = transformed(&coeffs, &ones);
                assert!(taken, "{coeffs:?}");
                assert_eq!(samples, as_in_c(&coeffs, &ones), "{coeffs:?}");
            }
        }
    }
}

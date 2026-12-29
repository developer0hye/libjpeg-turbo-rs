// libjpeg-turbo-rs: alloc prelude (no_std support, issue #356)
#[allow(unused_imports)]
use alloc::vec::Vec;
#[allow(unused_imports)]
use alloc::{format, vec};
/// Huffman optimization: symbol frequency gathering + optimal table generation.
///
/// Implements JPEG Annex K.2 algorithm to build optimal Huffman tables
/// from observed symbol frequencies, producing smaller output than the
/// standard JPEG tables.
/// Gather DC symbol frequency (category of the DC difference).
pub fn gather_dc_symbol(diff: i16, freq: &mut [u32; 257]) {
    let category = if diff == 0 {
        0u8
    } else {
        16 - diff.unsigned_abs().leading_zeros() as u8
    };
    freq[category as usize] += 1;
}

// One bit per nonzero AC coefficient in zigzag order. Bit zero is
// reserved for DC, which has a separate frequency table.
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
fn ac_bitmap_sse2(block: &[i16; 64]) -> u64 {
    use core::arch::x86_64::*;
    let mut zeros = 0u64;
    // SAFETY: SSE2 is enabled at compile time. Both unaligned loads
    // read eight disjoint i16 values inside a complete 16-value chunk.
    unsafe {
        let zero = _mm_setzero_si128();
        for (index, chunk) in block.chunks_exact(16).enumerate() {
            let low = _mm_loadu_si128(chunk.as_ptr().cast());
            let high = _mm_loadu_si128(chunk.as_ptr().add(8).cast());
            let packed = _mm_packs_epi16(_mm_cmpeq_epi16(low, zero), _mm_cmpeq_epi16(high, zero));
            zeros |= (_mm_movemask_epi8(packed) as u64) << (16 * index);
        }
    }
    !zeros & !1
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
use ac_bitmap_sse2 as ac_bitmap;

#[cfg(not(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2")))]
#[inline]
fn ac_bitmap(block: &[i16; 64]) -> u64 {
    let mut mask = 0u64;
    for (position, &value) in block.iter().enumerate() {
        mask |= u64::from(value != 0) << position;
    }
    mask & !1
}

/// Gather AC symbol frequencies from a zigzag-ordered coefficient block.
pub fn gather_ac_symbols(coeffs: &[i16; 64], freq: &mut [u32; 257]) {
    let mut mask = ac_bitmap(coeffs);
    let mut next = 1;
    while mask != 0 {
        let index = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        let zeros = index - next;
        if zeros >= 16 {
            freq[0xf0] += (zeros >> 4) as u32;
        }
        let size = 16 - coeffs[index].unsigned_abs().leading_zeros() as usize;
        freq[((zeros & 15) << 4) | size] += 1;
        next = index + 1;
    }
    if next < 64 {
        freq[0] += 1;
    }
}

/// Generate optimal Huffman table from symbol frequencies.
///
/// Returns (bits\[17\], huffval) in JPEG DHT format.
/// `freq[256]` is the pseudo-symbol. A zero count defaults to one.
///
/// Implements JPEG Annex K.2: build Huffman tree, compute code sizes,
/// limit to 16-bit max code length, and generate bits[]/huffval[].
pub fn gen_optimal_table(freq: &[u32; 257]) -> ([u8; 17], Vec<u8>) {
    build_table(&freq[..256], u64::from(freq[256].max(1)))
}

/// An interleaved lossless scan may have 3 * 65535 * 65535 samples.
/// Rescaling the frequencies would alter ties and change the DHT.
pub(super) fn gen_lossless_table(counts: &[u64; 17]) -> ([u8; 17], Vec<u8>) {
    build_table(counts, 1)
}

/// Summed chroma counts can exceed u32 on a full-sized 4:4:4 frame.
pub(super) fn gen_wide_table(counts: &[u64; 256]) -> ([u8; 17], Vec<u8>) {
    build_table(counts, 1)
}

fn build_table<T: Copy + Into<u64>>(frequencies: &[T], pseudo: u64) -> ([u8; 17], Vec<u8>) {
    // Compact in ascending symbol order, as in jpeg_gen_optimal_table.
    // Keep the pseudo-symbol last so it wins ties against real symbols.
    let mut freq_work = [0u64; 257];
    let mut nz_index = [0u8; 256];
    let mut n = 0;
    for (symbol, &value) in frequencies.iter().enumerate() {
        let count = value.into();
        if count != 0 {
            nz_index[n] = symbol as u8;
            freq_work[n] = count;
            n += 1;
        }
    }
    if n == 0 {
        return ([0u8; 17], Vec::new());
    }
    freq_work[n] = pseudo;
    n += 1;

    let mut codesize = [0u16; 257];
    let mut others = [-1i16; 257];
    // Both accepted histograms sum to far less than u64::MAX. C's
    // 1_000_000_001 sentinel can also occur as a real symbol frequency.
    const MERGED: u64 = u64::MAX;

    loop {
        // Find the two smallest active nodes.
        // Use <= (not <) to match C's tie-breaking: "In case of ties,
        // take the larger symbol number" (jchuff.c line 976-977).
        let mut c1: i16 = -1;
        let mut c2: i16 = -1;
        let mut v = MERGED - 1;
        let mut v2 = MERGED - 1;

        for (i, &fw) in freq_work[..n].iter().enumerate() {
            if fw <= v2 {
                if fw <= v {
                    c2 = c1;
                    v2 = v;
                    v = fw;
                    c1 = i as i16;
                } else {
                    v2 = fw;
                    c2 = i as i16;
                }
            }
        }

        // Done if we've merged everything into one frequency
        if c2 < 0 {
            break;
        }

        let v1u = c1 as usize;
        let v2u = c2 as usize;

        // Merge c2 into c1
        freq_work[v1u] += freq_work[v2u];
        freq_work[v2u] = MERGED;

        // Increment code sizes for all symbols in v1's chain
        codesize[v1u] += 1;
        let mut c = v1u;
        while others[c] >= 0 {
            c = others[c] as usize;
            codesize[c] += 1;
        }

        // Link c2's chain to c1's chain
        others[c] = c2;

        // Increment code sizes for all symbols in v2's chain
        codesize[v2u] += 1;
        let mut c = v2u;
        while others[c] >= 0 {
            c = others[c] as usize;
            codesize[c] += 1;
        }
    }

    // A binary tree with n leaves has depth at most n - 1. Highly
    // skewed counts can exceed 32 before JPEG length limiting. Record
    // the original lengths once and prefix-sum their counts to place
    // each real symbol by length and then by increasing symbol value.
    let mut bits = [0u16; 257];
    let mut longest = 0;
    for &len in &codesize[..n] {
        bits[len as usize] += 1;
        longest = longest.max(len as usize);
    }
    let mut next = [0u16; 257];
    let pseudo_len = codesize[n - 1] as usize;
    for len in 1..=longest {
        let real = bits[len - 1] - u16::from(len - 1 == pseudo_len);
        next[len] = next[len - 1] + real;
    }
    let mut huffval = vec![0u8; n - 1];
    for i in 0..n - 1 {
        let slot = &mut next[codesize[i] as usize];
        huffval[*slot as usize] = nz_index[i];
        *slot += 1;
    }

    // JPEG Annex K length limiting preserves the symbol order.
    for i in (17..=longest).rev() {
        while bits[i] != 0 {
            let mut j = i - 2;
            while bits[j] == 0 {
                j -= 1;
            }
            bits[i] -= 2;
            bits[i - 1] += 1;
            bits[j + 1] += 2;
            bits[j] -= 1;
        }
    }
    // Discard the last code to leave the all-ones sequence unused.
    let last = (1..=16).rev().find(|&i| bits[i] != 0).unwrap();
    bits[last] -= 1;
    let jpeg_bits = core::array::from_fn(|i| bits[i] as u8);
    (jpeg_bits, huffval)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gather_dc_zero_diff() {
        let mut freq = [0u32; 257];
        gather_dc_symbol(0, &mut freq);
        assert_eq!(freq[0], 1); // category 0
    }

    #[test]
    fn gather_dc_positive() {
        let mut freq = [0u32; 257];
        gather_dc_symbol(5, &mut freq);
        assert_eq!(freq[3], 1); // category 3 (5 fits in 3 bits)
    }

    #[test]
    fn gather_dc_negative() {
        let mut freq = [0u32; 257];
        gather_dc_symbol(-5, &mut freq);
        assert_eq!(freq[3], 1); // category 3
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    #[test]
    fn x86_ac_mask_preserves_every_coefficient_lane() {
        for i in 0..64 {
            for value in [i16::MIN, -256, -1, 0, 1, 256, i16::MAX] {
                let mut block = [0; 64];
                block[i] = value;
                let bit = u64::from(i != 0 && value != 0) << i;
                assert_eq!(ac_bitmap_sse2(&block), bit);
                assert_eq!(ac_bitmap(&block), bit);
            }
        }
    }

    #[test]
    fn every_ac_pair_matches_the_scalar_symbol_counts() {
        // Cover every position, including 15/16/31/32/47/48 zeros and
        // the last slot (no EOB). DC must never contribute to this mask.
        for first in 1..=63 {
            for last in first..=63 {
                let mut block = [0i16; 64];
                block[0] = 997;
                block[first] = 7;
                block[last] = -512;
                assert_eq!(ac_bitmap(&block), (1u64 << first) | (1u64 << last));
                let mut expected = [0u32; 257];
                let mut run = 0usize;
                for &value in &block[1..] {
                    if value == 0 {
                        run += 1;
                    } else {
                        expected[0xf0] += (run / 16) as u32;
                        let size = value.unsigned_abs().ilog2() as usize + 1;
                        expected[((run % 16) << 4) | size] += 1;
                        run = 0;
                    }
                }
                expected[0] += u32::from(run != 0);
                let mut actual = [0u32; 257];
                gather_ac_symbols(&block, &mut actual);
                assert_eq!(actual, expected, "AC positions {first}, {last}");
            }
        }
        let mut dense = [0u32; 257];
        gather_ac_symbols(&[-1i16; 64], &mut dense);
        let mut expected = [0u32; 257];
        expected[1] = 63;
        assert_eq!(dense, expected);
    }

    #[test]
    fn gather_ac_eob() {
        let mut freq = [0u32; 257];
        let coeffs = [0i16; 64]; // all zeros -> EOB after DC
        gather_ac_symbols(&coeffs, &mut freq);
        assert_eq!(freq[0x00], 1); // EOB
    }

    #[test]
    fn gather_ac_nonzero() {
        let mut freq = [0u32; 257];
        let mut coeffs = [0i16; 64];
        coeffs[1] = 3; // at position 1, value 3 -> run=0, size=2 -> symbol 0x02
        gather_ac_symbols(&coeffs, &mut freq);
        assert_eq!(freq[0x02], 1);
        assert_eq!(freq[0x00], 1); // EOB for remaining zeros
    }

    #[test]
    fn gather_ac_zrl() {
        let mut freq = [0u32; 257];
        let mut coeffs = [0i16; 64];
        // Put a nonzero at position 17 (16 zeros before it)
        coeffs[17] = 1; // run=16 -> ZRL + run=0,size=1 -> symbol 0x01
        gather_ac_symbols(&coeffs, &mut freq);
        assert_eq!(freq[0xF0], 1); // ZRL
        assert_eq!(freq[0x01], 1); // (0, 1)
        assert_eq!(freq[0x00], 1); // EOB
    }

    #[test]
    fn gen_optimal_table_from_uniform() {
        let mut freq = [1u32; 257];
        freq[256] = 1; // pseudo-symbol
        let (bits, values) = gen_optimal_table(&freq);
        // All code lengths should be <= 16
        let total: usize = bits[1..=16].iter().map(|&b| b as usize).sum();
        assert!(total <= 256); // 256 real symbols (excluding pseudo)
        assert!(total > 0);
        assert_eq!(total, values.len());
    }

    #[test]
    fn gen_optimal_table_pseudo_symbol_only() {
        // Regression test: only the pseudo-symbol (256) has non-zero freq.
        // This triggers when optimize_huffman is used with grayscale_from_color
        // and chroma tables have no real symbols. Previously panicked with
        // usize underflow in the code-length reduction loop.
        let mut freq = [0u32; 257];
        freq[256] = 1;
        let (bits, values) = gen_optimal_table(&freq);
        let total: usize = bits[1..=16].iter().map(|&b| b as usize).sum();
        assert_eq!(total, 0);
        assert!(values.is_empty());
    }

    #[test]
    fn gen_optimal_table_single_symbol() {
        let mut freq = [0u32; 257];
        freq[0] = 100;
        freq[256] = 1; // pseudo-symbol
        let (bits, values) = gen_optimal_table(&freq);
        let total: usize = bits[1..=16].iter().map(|&b| b as usize).sum();
        // Only 1 real symbol (symbol 0), pseudo-symbol gets removed
        assert_eq!(total, 1);
        assert_eq!(values.len(), 1);
        assert_eq!(values[0], 0);
    }

    #[test]
    fn gen_optimal_table_two_symbols() {
        let mut freq = [0u32; 257];
        freq[0] = 50;
        freq[1] = 50;
        freq[256] = 1; // pseudo-symbol
        let (bits, _values) = gen_optimal_table(&freq);
        let total: usize = bits[1..=16].iter().map(|&b| b as usize).sum();
        assert_eq!(total, 2); // 2 real symbols
    }

    #[test]
    fn gen_optimal_table_code_lengths_valid() {
        // Skewed distribution: one very frequent symbol + many rare
        let mut freq = [0u32; 257];
        freq[0] = 10000;
        for i in 1..20 {
            freq[i] = 1;
        }
        freq[256] = 1;
        let (bits, values) = gen_optimal_table(&freq);
        // Slot 0 of the JPEG DHT bits array is unused, and every code
        // must fit in 16 bits: all 20 real symbols land in lengths 1..=16.
        assert_eq!(bits[0], 0);
        let total: usize = bits[1..=16].iter().map(|&b| b as usize).sum();
        assert_eq!(total, 20);
        assert_eq!(values.len(), 20);
    }

    #[test]
    fn gen_optimal_table_keeps_categories_above_the_old_merge_sentinel() {
        let mut freq = [0u32; 257];
        // The weight-1 pseudo-symbol merges with the 1, then with 2,
        // then 4. Removing its length-4 code leaves one real code per level.
        freq[..4].copy_from_slice(&[u32::MAX, 4, 2, 1]);
        let (bits, values) = gen_optimal_table(&freq);
        assert_eq!(&bits[1..=4], &[1, 1, 1, 1]);
        assert_eq!(values, [0, 1, 2, 3]);
    }

    #[test]
    fn gen_optimal_table_limits_deep_trees_and_counts_all_256_symbols() {
        let mut skewed = [0u32; 257];
        skewed[..2].copy_from_slice(&[1, 2]);
        for i in 2..40 {
            skewed[i] = skewed[i - 1] + skewed[i - 2];
        }
        for (freq, count) in [(skewed, 40), ([1; 257], 256)] {
            let (bits, mut values) = gen_optimal_table(&freq);
            let n: usize = bits.iter().map(|&v| usize::from(v)).sum();
            assert_eq!(n, count);
            values.sort_unstable();
            assert_eq!(values, (0..count).map(|q| q as u8).collect::<Vec<_>>());
            let occupied: u32 = bits
                .iter()
                .enumerate()
                .skip(1)
                .map(|(len, &n)| u32::from(n) << (16 - len))
                .sum();
            assert!(occupied < 65536, "all-ones code must remain unused");
        }
    }
}

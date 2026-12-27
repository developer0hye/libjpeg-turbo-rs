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
/// `freq[256]` is the pseudo-symbol (must have count >= 1).
///
/// Implements JPEG Annex K.2: build Huffman tree, compute code sizes,
/// limit to 16-bit max code length, and generate bits[]/huffval[].
pub fn gen_optimal_table(freq: &[u32; 257]) -> ([u8; 17], Vec<u8>) {
    // Match C's jchuff.c jpeg_gen_optimal_table exactly:
    // Compact nonzero frequencies in original symbol order (0..256),
    // preserving nz_index mapping. Do NOT sort by frequency.
    let mut freq_work = [0i64; 257];
    let mut nz_index = [0usize; 257];
    let mut n: usize = 0;
    // Ensure pseudo-symbol 256 has nonzero count
    let mut freq_copy = *freq;
    freq_copy[256] = freq_copy[256].max(1);
    for (i, &f) in freq_copy.iter().enumerate() {
        if f > 0 {
            nz_index[n] = i;
            freq_work[n] = f as i64;
            n += 1;
        }
    }

    if n <= 1 {
        // n==0: no symbols at all; n==1: only the pseudo-symbol (256).
        // Either way, there are no real symbols to encode.
        return ([0u8; 17], Vec::new());
    }

    // symbols array for compatibility with sym_codesize mapping later
    let symbols: Vec<(u32, usize)> = (0..n).map(|i| (freq_work[i] as u32, nz_index[i])).collect();

    // Build Huffman tree using the package-merge-like approach from jchuff.c.
    // We use the standard algorithm: repeatedly merge two smallest nodes.
    // codesize[i] = code length for symbol index i in the sorted array.
    let mut codesize = vec![0u32; n];

    // "others" array for tree traversal (-1 = no link)
    let mut others = vec![-1i32; n];

    // Repeatedly merge the two smallest-frequency nodes.
    // Matches C jchuff.c lines 974-1024 exactly.
    const MERGED: i64 = 1_000_000_001;

    loop {
        // Find the two smallest active nodes.
        // Use <= (not <) to match C's tie-breaking: "In case of ties,
        // take the larger symbol number" (jchuff.c line 976-977).
        let mut c1: i32 = -1;
        let mut c2: i32 = -1;
        let mut v: i64 = 1_000_000_000;
        let mut v2: i64 = 1_000_000_000;

        for (i, &fw) in freq_work[..n].iter().enumerate() {
            if fw <= v2 {
                if fw <= v {
                    c2 = c1;
                    v2 = v;
                    v = fw;
                    c1 = i as i32;
                } else {
                    v2 = fw;
                    c2 = i as i32;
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
        freq_work[v2u] = MERGED; // mark merged (matching C's 1000000001L)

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

    // Count how many symbols have each code size
    let mut bits = [0u8; 33]; // temporary, larger than needed
    for &cs_val in &codesize[..n] {
        if cs_val > 0 {
            let cs = cs_val as usize;
            if cs < 33 {
                bits[cs] += 1;
            }
        }
    }

    // Limit code lengths to 16 bits (JPEG maximum).
    // Matches C jchuff.c lines 1058-1074 exactly.
    {
        let mut i: usize = 32.min(bits.len() - 1);
        while i > 16 {
            while bits[i] > 0 {
                let mut j: usize = i - 2;
                while bits[j] == 0 {
                    j -= 1;
                }
                bits[i] -= 2;
                bits[i - 1] += 1;
                bits[j + 1] += 2;
                bits[j] -= 1;
            }
            i -= 1;
        }
        // Remove pseudo-symbol (256) from largest codelength still in use
        while bits[i] == 0 {
            i -= 1;
        }
        bits[i] -= 1;
    }

    // Build JPEG bits[1..=16]
    let mut jpeg_bits = [0u8; 17];
    jpeg_bits[1..=16].copy_from_slice(&bits[1..=16]);

    // Generate huffval: C uses bit_pos[codesize[i]] with nz_index ordering
    // (jchuff.c lines 1041-1085). nz_index is in ascending symbol value order.
    // Since Rust's `symbols` is sorted by frequency, we need to map back
    // to symbol value order.
    //
    // Build sym_codesize[symbol_value] = codesize for that symbol.
    let mut sym_codesize = [0u32; 257];
    for i in 0..n {
        sym_codesize[symbols[i].1] = codesize[i];
    }

    // Compute bit_pos from original codesizes
    let mut bit_pos = [0usize; 33];
    {
        let mut p: usize = 0;
        for (len, bp) in bit_pos.iter_mut().enumerate().skip(1) {
            *bp = p;
            p += sym_codesize.iter().filter(|&&cs| cs == len as u32).count();
        }
    }

    // Place symbols in ascending symbol value order, grouped by code length.
    let total_symbols: usize = sym_codesize[..256].iter().filter(|&&cs| cs > 0).count();
    let mut huffval = vec![0u8; total_symbols];
    for (sym, &cs) in sym_codesize[..256].iter().enumerate() {
        if cs > 0 {
            let cs_usize = cs as usize;
            huffval[bit_pos[cs_usize]] = sym as u8;
            bit_pos[cs_usize] += 1;
        }
    }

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
}

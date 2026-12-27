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

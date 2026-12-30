//! The SSE2 kernel of the progressive AC scans ([`crate::encode::ac_scan`]).

use core::arch::x86_64::*;

use super::ymm::chunks;
use crate::encode::ac_scan::Magnitudes;

/// What [`crate::encode::ac_scan::scalar_magnitudes`] computes.
#[inline(always)]
pub(crate) fn magnitudes(block: &[i16; 64], al: u8) -> Magnitudes {
    // SAFETY: every x86-64 processor has SSE2.
    unsafe { magnitudes_sse2(block, al) }
}

#[target_feature(enable = "sse2")]
#[inline]
fn magnitudes_sse2(block: &[i16; 64], al: u8) -> Magnitudes {
    let shift: __m128i = _mm_cvtsi32_si128(al.into());
    let one: __m128i = _mm_set1_epi8(1);
    let mut all: Magnitudes = Magnitudes::default();
    for (index, row) in chunks::<i16, 16>(block).enumerate() {
        let at: usize = 16 * index;
        let (a, b): (__m128i, __m128i) = (load::<0>(row), load::<8>(row));
        let (sign_a, sign_b): (__m128i, __m128i) =
            (_mm_srai_epi16::<15>(a), _mm_srai_epi16::<15>(b));
        // The magnitude of -32,768 is right as a word without a sign.
        let a: __m128i = _mm_srl_epi16(_mm_sub_epi16(_mm_xor_si128(a, sign_a), sign_a), shift);
        let b: __m128i = _mm_srl_epi16(_mm_sub_epi16(_mm_xor_si128(b, sign_b), sign_b), shift);
        // Saturation makes no 0 and no 1 of another magnitude.
        let bytes: __m128i = _mm_packs_epi16(a, b);
        let zero: u64 = signs(_mm_cmpeq_epi8(bytes, _mm_setzero_si128()));
        all.nonzero |= (zero ^ 0xFFFF) << at;
        all.one |= signs(_mm_cmpeq_epi8(bytes, one)) << at;
        all.odd |= signs(_mm_packs_epi16(
            _mm_slli_epi16::<15>(a),
            _mm_slli_epi16::<15>(b),
        )) << at;
        all.negative |= signs(_mm_packs_epi16(sign_a, sign_b)) << at;
    }
    all
}

/// One bit for each byte, set if it is negative.
#[target_feature(enable = "sse2")]
#[inline]
fn signs(bytes: __m128i) -> u64 {
    _mm_movemask_epi8(bytes) as u64
}

#[target_feature(enable = "sse2")]
#[inline]
fn load<const AT: usize>(from: &[i16; 16]) -> __m128i {
    const { assert!(AT + 8 <= 16) };
    // SAFETY: eight words from `AT` on lie within the array.
    unsafe { _mm_loadu_si128(from.as_ptr().add(AT).cast()) }
}

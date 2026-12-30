//! AVX2 instructions one by one, for kernels whose speed depends on which
//! instructions run.
//!
//! Two habits of the compiler made the AVX2 kernels up to a third slower than
//! they were written (read in the machine code of ten Rust versions, timed on
//! a Comet Lake i5):
//!
//! * LLVM takes chains of shuffles, unpacks, packs and blends apart and builds
//!   them anew, often from more shuffles. Intel cores before Ice Lake have one
//!   port for shuffles.
//! * Rust 1.96 to 1.98 define `_mm*_pack*` as a clamp, a narrowing and a
//!   shuffle, and their LLVM leaves the clamp, two more instructions, in front
//!   of every pack.
//!
//! An `asm!` block of one or two instructions is opaque to both. Those that are
//! not affected stay ordinary intrinsics.
//!
//! Every function here is safe to call where AVX2 is enabled: registers are
//! passed by value, and memory only as references to arrays of the exact size,
//! so a kernel made of these functions needs no `unsafe` of its own.

use core::arch::asm;
use core::arch::x86_64::*;

/// 32 bytes at a place that `vpshufb` can read directly.
#[repr(align(32))]
pub(super) struct Table(pub(super) [u8; 32]);

/// The whole chunks of `N` items of a slice (`as_chunks` is newer than the
/// oldest supported Rust).
#[inline]
pub(super) fn chunks<T, const N: usize>(slice: &[T]) -> impl Iterator<Item = &[T; N]> {
    slice
        .chunks_exact(N)
        .map(|chunk| chunk.try_into().expect("a chunk has N items"))
}

/// The same for writing.
#[inline]
pub(super) fn chunks_mut<T, const N: usize>(slice: &mut [T]) -> impl Iterator<Item = &mut [T; N]> {
    slice
        .chunks_exact_mut(N)
        .map(|chunk| chunk.try_into().expect("a chunk has N items"))
}

/// At most `N` bytes, zeros behind them.
#[inline]
pub(super) fn padded<const N: usize>(bytes: &[u8]) -> [u8; N] {
    let mut array: [u8; N] = [0; N];
    array[..bytes.len()].copy_from_slice(bytes);
    array
}

/// 32 bytes, or 16 in the lower half and zeros above.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load<const N: usize>(from: &[u8; N]) -> __m256i {
    const { assert!(N == 32 || N == 16) };
    // SAFETY: reads as many bytes as the array has (32 or 16, asserted above);
    // neither load has an alignment need.
    unsafe {
        if N == 32 {
            _mm256_loadu_si256(from.as_ptr().cast())
        } else {
            _mm256_zextsi128_si256(_mm_loadu_si128(from.as_ptr().cast()))
        }
    }
}

/// The 16 bytes from `from[AT]` on, in both halves.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load_twice<const AT: usize, const N: usize>(from: &[u8; N]) -> __m256i {
    const { assert!(AT + 16 <= N) };
    // SAFETY: reads 16 bytes that lie inside the array (asserted above); the
    // load has no alignment need.
    _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(from.as_ptr().add(AT).cast()) })
}

/// 16 bytes as words.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load_widened(from: &[u8; 16]) -> __m256i {
    // SAFETY: reads the 16 bytes of the array; the load has no alignment need.
    _mm256_cvtepu8_epi16(unsafe { _mm_loadu_si128(from.as_ptr().cast()) })
}

/// 8 bytes as words, in both halves.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load_widened_twice(from: &[u8; 8]) -> __m256i {
    // SAFETY: reads the 8 bytes of the array; the load has no alignment need.
    let bytes: __m128i = unsafe { _mm_loadl_epi64(from.as_ptr().cast()) };
    _mm256_cvtepu8_epi16(_mm_broadcastq_epi64(bytes))
}

/// 8 bytes as words in the lower half, 8 others in the upper.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load_widened_apart(lower: &[u8; 8], upper: &[u8; 8]) -> __m256i {
    // SAFETY: each load reads the 8 bytes of its array and has no alignment
    // need.
    let (lower, upper): (__m128i, __m128i) = unsafe {
        (
            _mm_loadl_epi64(lower.as_ptr().cast()),
            _mm_loadl_epi64(upper.as_ptr().cast()),
        )
    };
    _mm256_cvtepu8_epi16(_mm_unpacklo_epi64(lower, upper))
}

/// 16 bytes in the lower half, 16 others in the upper.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load_apart(lower: &[u8; 16], upper: &[u8; 16]) -> __m256i {
    // SAFETY: each load reads the 16 bytes of its array and has no alignment
    // need.
    unsafe { _mm256_loadu2_m128i(upper.as_ptr().cast(), lower.as_ptr().cast()) }
}

/// The 16 words from `from[AT]` on.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load_words<const AT: usize, const N: usize>(from: &[i16; N]) -> __m256i {
    const { assert!(AT + 16 <= N) };
    // SAFETY: reads 16 words that lie inside the array (asserted above); the
    // load has no alignment need.
    unsafe { _mm256_loadu_si256(from.as_ptr().add(AT).cast()) }
}

/// The 8 words from `from[AT]` on, in both halves.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load_words_twice<const AT: usize, const N: usize>(from: &[i16; N]) -> __m256i {
    const { assert!(AT + 8 <= N) };
    // SAFETY: reads 8 words that lie inside the array (asserted above); the
    // load has no alignment need.
    _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(from.as_ptr().add(AT).cast()) })
}

/// The 8 words from `from[LOWER]` on in the lower half, those from
/// `from[UPPER]` on in the upper.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load_words_apart<const LOWER: usize, const UPPER: usize, const N: usize>(
    from: &[i16; N],
) -> __m256i {
    const { assert!(LOWER + 8 <= N && UPPER + 8 <= N) };
    let from: *const i16 = from.as_ptr();
    // SAFETY: both loads read 8 words that lie inside the array (asserted
    // above); neither needs alignment.
    unsafe { _mm256_loadu2_m128i(from.add(UPPER).cast(), from.add(LOWER).cast()) }
}

/// The same for quantization steps.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load_steps_apart<const LOWER: usize, const UPPER: usize, const N: usize>(
    from: &[u16; N],
) -> __m256i {
    const { assert!(LOWER + 8 <= N && UPPER + 8 <= N) };
    let from: *const u16 = from.as_ptr();
    // SAFETY: both loads read 8 words that lie inside the array (asserted
    // above); neither needs alignment.
    unsafe { _mm256_loadu2_m128i(from.add(UPPER).cast(), from.add(LOWER).cast()) }
}

/// The 8 quantization steps from `from[AT]` on, as words, in both halves.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load_steps_twice<const AT: usize, const N: usize>(from: &[u16; N]) -> __m256i {
    const { assert!(AT + 8 <= N) };
    // SAFETY: reads 8 words that lie inside the array (asserted above); the
    // load has no alignment need.
    _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(from.as_ptr().add(AT).cast()) })
}

/// The 4 floats from `from[AT]` on, in both halves.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load_floats_twice<const AT: usize, const N: usize>(from: &[f32; N]) -> __m256 {
    const { assert!(AT + 4 <= N) };
    // SAFETY: reads 4 floats that lie inside the array (asserted above); the
    // load has no alignment need.
    let floats: __m128 = unsafe { _mm_loadu_ps(from.as_ptr().add(AT)) };
    _mm256_set_m128(floats, floats)
}

/// The 16 quantization steps from `from[AT]` on, as words.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn load_steps<const AT: usize, const N: usize>(from: &[u16; N]) -> __m256i {
    const { assert!(AT + 16 <= N) };
    // SAFETY: reads 16 words that lie inside the array (asserted above); the
    // load has no alignment need.
    unsafe { _mm256_loadu_si256(from.as_ptr().add(AT).cast()) }
}

/// The 32 bytes of `v` to `to[AT..]`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store<const AT: usize, const N: usize>(v: __m256i, to: &mut [u8; N]) {
    const { assert!(AT + 32 <= N) };
    // SAFETY: writes 32 bytes that lie inside the array (asserted above); the
    // store has no alignment need.
    unsafe { _mm256_storeu_si256(to.as_mut_ptr().add(AT).cast(), v) }
}

/// The 16 words of `v` to `to[AT..]`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store_words<const AT: usize, const N: usize>(v: __m256i, to: &mut [i16; N]) {
    const { assert!(AT + 16 <= N) };
    // SAFETY: writes 16 words that lie inside the array (asserted above); the
    // store has no alignment need.
    unsafe { _mm256_storeu_si256(to.as_mut_ptr().add(AT).cast(), v) }
}

/// The lower 16 bytes of `v` to `to[AT..]`, the upper 16 to `to[AT + FAR..]`.
///
/// Written with intrinsics, LLVM joins neighbouring stores of this kind into
/// 32-byte ones and pays for each with a shuffle: 4 to 20% of a colour kernel.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store_halves<const AT: usize, const FAR: usize, const N: usize>(
    v: __m256i,
    to: &mut [u8; N],
) {
    const { assert!(AT + 16 <= N && AT + FAR + 16 <= N) };
    // SAFETY: both stores write 16 bytes that lie inside the array (asserted
    // above); neither needs alignment.
    unsafe {
        asm!(
            "vmovdqu xmmword ptr [{to} + {low}], {v:x}",
            "vextracti128 xmmword ptr [{to} + {high}], {v:y}, 1",
            to = in(reg) to.as_mut_ptr(),
            v = in(ymm_reg) v,
            low = const AT,
            high = const AT + FAR,
            options(nostack, preserves_flags),
        );
    }
}

/// The lower 8 words of `v` to `lower[AT..]`, the upper 8 to `upper[AT..]`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store_words_apart<const AT: usize, const N: usize>(
    v: __m256i,
    lower: &mut [i16; N],
    upper: &mut [i16; N],
) {
    const { assert!(AT + 8 <= N) };
    // SAFETY: both stores write 8 words that lie inside their array (asserted
    // above); neither needs alignment.
    unsafe {
        _mm256_storeu2_m128i(
            upper.as_mut_ptr().add(AT).cast(),
            lower.as_mut_ptr().add(AT).cast(),
            v,
        );
    }
}

/// The lower 8 words of `v` to `to[LOWER..]`, the upper 8 to `to[UPPER..]`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store_word_halves<const LOWER: usize, const UPPER: usize, const N: usize>(
    v: __m256i,
    to: &mut [i16; N],
) {
    const { assert!(LOWER + 8 <= N && UPPER + 8 <= N) };
    let to: *mut i16 = to.as_mut_ptr();
    // SAFETY: both stores write 8 words that lie inside the array (asserted
    // above); neither needs alignment.
    unsafe { _mm256_storeu2_m128i(to.add(UPPER).cast(), to.add(LOWER).cast(), v) }
}

/// The lower 16 bytes of `v` to `to[AT..]`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store_lower_half<const AT: usize, const N: usize>(v: __m256i, to: &mut [u8; N]) {
    const { assert!(AT + 16 <= N) };
    // SAFETY: writes 16 bytes that lie inside the array (asserted above); the
    // store has no alignment need.
    unsafe { _mm_storeu_si128(to.as_mut_ptr().add(AT).cast(), _mm256_castsi256_si128(v)) }
}

/// `vpshufb` with its table in memory, which leaves a register free.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn shuffle_bytes(v: __m256i, table: &'static Table) -> __m256i {
    let r: __m256i;
    // SAFETY: reads one register and the 32 aligned bytes of `table`, writes
    // one register.
    unsafe {
        asm!(
            "vpshufb {r}, {v}, ymmword ptr [{table}]",
            r = lateout(ymm_reg) r,
            v = in(ymm_reg) v,
            table = in(reg) table.0.as_ptr(),
            options(pure, readonly, nostack, preserves_flags),
        );
    }
    r
}

/// Instructions that read two registers and write one.
macro_rules! two_registers {
    ($($(#[$doc:meta])* $name:ident = $instruction:literal;)*) => { $(
        $(#[$doc])*
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn $name(a: __m256i, b: __m256i) -> __m256i {
            let r: __m256i;
            // SAFETY: one AVX2 instruction that reads two registers and
            // writes one; no memory, no flags.
            unsafe {
                asm!(
                    $instruction,
                    r = lateout(ymm_reg) r,
                    a = in(ymm_reg) a,
                    b = in(ymm_reg) b,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
            r
        }
    )* }
}
two_registers! {
    /// Double words to words with saturation, in each half `a` before `b`.
    pack_dwords = "vpackssdw {r}, {a}, {b}";
    /// Words to signed bytes with saturation, in each half `a` before `b`.
    pack_words = "vpacksswb {r}, {a}, {b}";
    /// Words to unsigned bytes with saturation, in each half `a` before `b`.
    pack_words_unsigned = "vpackuswb {r}, {a}, {b}";
    /// The upper halves of the products of unsigned words. (From these and the
    /// lower halves LLVM makes products of double words, eight instructions
    /// for two.)
    high_products = "vpmulhuw {r}, {a}, {b}";
    /// `(a + b + 1) / 2` for unsigned words.
    averages = "vpavgw {r}, {a}, {b}";
    low_bytes = "vpunpcklbw {r}, {a}, {b}";
    high_bytes = "vpunpckhbw {r}, {a}, {b}";
    low_words = "vpunpcklwd {r}, {a}, {b}";
    high_words = "vpunpckhwd {r}, {a}, {b}";
    low_dwords = "vpunpckldq {r}, {a}, {b}";
    high_dwords = "vpunpckhdq {r}, {a}, {b}";
    low_qwords = "vpunpcklqdq {r}, {a}, {b}";
    high_qwords = "vpunpckhqdq {r}, {a}, {b}";
    /// The lower halves of `a` and `b`.
    lower_halves = "vperm2i128 {r}, {a}, {b}, 0x20";
    /// The upper halves of `a` and `b`.
    upper_halves = "vperm2i128 {r}, {a}, {b}, 0x31";
    /// The upper half of `a` and the lower of `b`.
    inner_halves = "vperm2i128 {r}, {a}, {b}, 0x21";
    /// The lower half of `a` and the upper of `b`.
    outer_halves = "vpblendd {r}, {a}, {b}, 0xF0";
}

/// [`pack_words`] for registers of 16 bytes.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn pack_eight_words(a: __m128i, b: __m128i) -> __m128i {
    let r: __m128i;
    // SAFETY: one AVX instruction that reads two registers and writes one; no
    // memory, no flags.
    unsafe {
        asm!(
            "vpacksswb {r}, {a}, {b}",
            r = lateout(xmm_reg) r,
            a = in(xmm_reg) a,
            b = in(xmm_reg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    r
}

macro_rules! one_register {
    ($($(#[$doc:meta])* $name:ident = $instruction:literal;)*) => { $(
        $(#[$doc])*
        #[inline]
        #[target_feature(enable = "avx2")]
        pub(super) fn $name(a: __m256i) -> __m256i {
            let r: __m256i;
            // SAFETY: one AVX2 instruction that reads one register and writes
            // one; no memory, no flags.
            unsafe {
                asm!(
                    $instruction,
                    r = lateout(ymm_reg) r,
                    a = in(ymm_reg) a,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
            r
        }
    )* };
}
one_register! {
    /// The quarters 0, 2, 1, 3 of `a`.
    swap_middle_quarters = "vpermq {r}, {a}, 0xD8";
    /// The quarters 1, 3, 0, 2 of `a`.
    odd_quarters_first = "vpermq {r}, {a}, 0x8D";
    /// The lower half of `a`, twice.
    lower_half_twice = "vpermq {r}, {a}, 0x44";
    /// The upper half of `a`, twice.
    upper_half_twice = "vpermq {r}, {a}, 0xEE";
}

/// Words of `a`, or of `b` where `MASK` (for each half the same 8 bits) is set.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn blend_words<const MASK: i32>(a: __m256i, b: __m256i) -> __m256i {
    let r: __m256i;
    // SAFETY: one AVX2 instruction that reads two registers and writes one;
    // no memory, no flags.
    unsafe {
        asm!(
            "vpblendw {r}, {a}, {b}, {mask}",
            r = lateout(ymm_reg) r,
            a = in(ymm_reg) a,
            b = in(ymm_reg) b,
            mask = const MASK,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    r
}

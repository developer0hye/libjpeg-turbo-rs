//! SIMD dispatch layer for hot-path JPEG decode and encode operations.
//!
//! Resolves function pointers once at init time via `detect()` / `detect_encoder()`.
//! On aarch64, NEON is always available (ARMv8 mandatory).
//! On non-Wasm targets with `std`, `JSIMD_FORCENONE=1` selects scalar
//! routines for these tables and standalone YUV conversion. JPEG kernels
//! with their own architecture dispatch may still use SIMD (P4-272).

// P4-135 criterion 2 (#474): the arch kernel modules are crate-private. They
// were `pub` only because the SIMD suites lived in `tests/` and reached them
// through `libjpeg_turbo_rs::simd::*`; those suites now live in this module,
// so the kernels are no longer callable from a downstream crate.
//
// `detect`, `detect_encoder`, `SimdRoutines` and `QuantDivisors` stay public:
// `benches/{decode,encode}.rs` use them to select a routine set, and they
// reach kernels only through the dispatch table, never by path. There is no
// trade-off between benchmark coverage and reachability here.
//
// Module privacy alone was not enough, though. `detect()` is public and used
// to return a table whose safe `fn`-pointer fields were `pub`, which put the
// same unvalidated kernels one field access away from a downstream crate —
// P4-135 criterion 4. The fields carrying a `width`-versus-length precondition
// are now `pub(crate)`, fronted by validating methods on the two tables; see
// `SimdRoutines` for which fields that covers and why the rest are exempt.
pub(crate) mod scalar;

use crate::common::types::{DctMethod, PixelFormat};

#[cfg(test)]
mod kernel_bounds_tests;
#[cfg(test)]
mod neon_color_tests;
#[cfg(test)]
mod neon_idct_tests;
#[cfg(test)]
mod neon_upsample_tests;
#[cfg(test)]
mod simd_avx2_encode_tests;
#[cfg(test)]
mod simd_avx2_tests;
#[cfg(test)]
mod simd_dispatch_tests;
#[cfg(test)]
mod simd_neon_encode_tests;
#[cfg(test)]
mod simd_neon_scaled_tests;
#[cfg(test)]
pub(crate) mod simd_parity_tests;
#[cfg(test)]
mod simd_x86_tests;

// P4-135 criterion 5 (#474): arch backends compile only under the Cargo
// `simd` feature. The wasm32 backend additionally requires the `simd128`
// *target* feature at compile time — its kernels are `core::arch::wasm32`
// intrinsics, wasm has no runtime feature detection, and an engine without
// SIMD support rejects a module containing SIMD instructions at validation,
// so baseline `wasm32` builds must not contain them at all. Every call site
// uses the same predicate as its module gate (P4-143 aligned them); the
// `not(...)` complements select the scalar fallback documented in
// `crates/libjpeg-turbo-rs-wasm/README.md`.
//
// The first attempt at this narrowing introduced a compile break for baseline
// `wasm32` that the whole matrix missed, because `.cargo/config.toml` forces
// `+simd128` on every in-tree build (P4-143); review caught it before it
// shipped. The wasm workflow now carries a baseline leg that builds both wasm
// targets with the config's rustflags overridden and warnings denied, so a
// call site that drifts from these predicates fails CI instead of a
// downstream consumer's build.
#[cfg(all(target_arch = "aarch64", feature = "simd"))]
pub(crate) mod aarch64;

#[cfg(all(target_arch = "x86_64", feature = "simd"))]
pub(crate) mod x86_64;

#[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
pub(crate) mod wasm32;

/// Work in plain Rust that shifts by variable counts all the time.
///
/// `run` has to be `#[inline(always)]`, and so has everything in its loop: what
/// is a function of its own is not compiled for the instructions that
/// [`run_bit_work`] adds.
pub(crate) trait BitWork {
    type Output;
    fn run(self) -> Self::Output;
}

/// Does `work`, on x86-64 with BMI1, BMI2, LZCNT and POPCNT if the processor has
/// them. The shifts among them need no fixed register for the count and leave the
/// flags alone.
#[inline(always)]
pub(crate) fn run_bit_work<W: BitWork>(work: W) -> W::Output {
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    return x86_64::bit_ops::run(work);
    #[cfg(not(all(target_arch = "x86_64", feature = "simd")))]
    work.run()
}

/// Bytes per pixel written by every kernel behind `ycbcr_to_rgb_row` and read
/// by every kernel behind `rgb_to_ycbcr_row`.
const RGB_BYTES_PER_PIXEL: usize = 3;

/// Shared by the validating wrappers: `width` samples must fit in `slice`.
///
/// Split out so the panic message names the entry point rather than the
/// helper, which is what a caller needs in order to fix the call.
#[inline]
#[track_caller]
fn require_samples(entry: &str, plane: &str, slice_len: usize, width: usize) {
    assert!(
        slice_len >= width,
        "{entry}: `{plane}` holds {slice_len} samples but width is {width}; the \
         SIMD kernels index up to `width` with unchecked loads and stores"
    );
}

/// Shared by the validating wrappers: `width * bytes_per_pixel` bytes must fit.
///
/// The multiplication is `checked_mul` so an attacker-influenced `width` cannot
/// wrap into a small product that a short buffer appears to satisfy.
#[inline]
#[track_caller]
fn require_bytes(entry: &str, plane: &str, slice_len: usize, width: usize, bpp: usize) {
    let needed: usize = width.checked_mul(bpp).unwrap_or_else(|| {
        panic!("{entry}: width {width} × {bpp} bytes per pixel overflows `usize`")
    });
    assert!(
        slice_len >= needed,
        "{entry}: `{plane}` holds {slice_len} bytes but width {width} needs \
         {needed} ({bpp} bytes per pixel)"
    );
}

/// Converts one row of `y.len()` pixels whose chroma has half as many columns:
/// libjpeg's triangle filter ("fancy upsampling") and the color conversion in
/// one pass.
///
/// `near` holds the nearest row of Cb and of Cr, `far` the second nearest ones
/// (4:2:0) or nothing (4:2:2); each row holds at least `y.len().div_ceil(2)`
/// samples. `sums` is scratch memory of [`half_chroma_scratch_len`] words, and
/// `out` holds at least the bytes of the row. A kernel of this type checks the
/// lengths itself and panics if one is too short.
pub(crate) type HalfChromaRow =
    fn(y: &[u8], near: [&[u8]; 2], far: Option<[&[u8]; 2]>, sums: &mut [i16], out: &mut [u8]);

/// Words of scratch memory that a [`HalfChromaRow`] needs for `columns`
/// columns of chroma: both planes, with the columns that a vector of 16
/// reads before the first and behind the last.
pub(crate) const fn half_chroma_scratch_len(columns: usize) -> usize {
    2 * (columns + 18)
}

/// Repeats each sample of a gray row for every color of a pixel; a fourth byte
/// becomes 255. `out` holds at least the bytes of `gray.len()` pixels; a kernel
/// of this type checks that itself and panics if it does not.
pub(crate) type GrayRow = fn(gray: &[u8], out: &mut [u8]);

/// Function-pointer dispatch table for SIMD-accelerated decode operations.
///
/// # Why some fields are public and others are not
///
/// Kernels behind this table are `target_feature` functions, and some index on
/// a `width` argument using unchecked loads and stores. A field is `pub` only
/// where the type alone makes that impossible to get wrong (P4-135, #474):
///
/// * `idct_islow` / `idct_ifast` / `idct_float` — **`pub`**. Every parameter is
///   a fixed-size array reference, so the lengths are in the type and no
///   argument choice can drive the kernel out of bounds.
/// * `ycbcr_to_rgb_row` / `fancy_upsample_h2v1` — **`pub(crate)`**. Both carry a
///   length precondition that the type does not express, so calling them is
///   only safe once that precondition is checked. External callers go through
///   the identically named methods below, which check it first.
/// * `half_chroma_row` / `gray_row` — **`pub(crate)`**. They hand out a kernel
///   that checks its lengths itself; only the decoder needs them.
pub struct SimdRoutines {
    /// Combined dequant + IDCT (ISLOW) + level-shift + clamp → u8 output.
    /// `coeffs` and `quant` are both in natural (row-major) order.
    pub idct_islow: fn(coeffs: &[i16; 64], quant: &[u16; 64], output: &mut [u8; 64]),

    /// Combined dequant + IDCT (IFAST) + level-shift + clamp → u8 output.
    pub idct_ifast: fn(coeffs: &[i16; 64], quant: &[u16; 64], output: &mut [u8; 64]),

    /// Combined dequant + IDCT (Float) + level-shift + clamp → u8 output.
    pub idct_float: fn(coeffs: &[i16; 64], quant: &[u16; 64], output: &mut [u8; 64]),

    /// YCbCr → interleaved RGB, one row.
    ///
    /// Crate-private: `y`, `cb` and `cr` must each hold at least `width`
    /// samples and `rgb` at least `width * 3` bytes. Call
    /// [`SimdRoutines::ycbcr_to_rgb_row()`] to have that checked.
    #[allow(clippy::type_complexity)]
    pub(crate) ycbcr_to_rgb_row: fn(y: &[u8], cb: &[u8], cr: &[u8], rgb: &mut [u8], width: usize),

    /// Fancy horizontal 2x upsample, one row.
    ///
    /// Crate-private: `input` must hold at least `in_width` samples and
    /// `output` at least `in_width * 2`. Call
    /// [`SimdRoutines::fancy_upsample_h2v1()`] to have that checked.
    pub(crate) fancy_upsample_h2v1: fn(input: &[u8], in_width: usize, output: &mut [u8]),

    /// The kernel that upsamples 4:2:0 or 4:2:2 chroma and converts to a pixel
    /// format in one pass, where this build and CPU have one. Without it the
    /// decoder upsamples a row of each plane and converts them afterwards.
    pub(crate) half_chroma_row: fn(format: PixelFormat) -> Option<HalfChromaRow>,

    /// The kernel that expands gray rows to a pixel format, where this build
    /// and CPU have one that beats a plain loop.
    pub(crate) gray_row: fn(format: PixelFormat) -> Option<GrayRow>,
}

impl SimdRoutines {
    /// YCbCr → interleaved RGB, one row, with the kernel's length precondition
    /// checked first.
    ///
    /// The CPU-feature half of the precondition is discharged by construction:
    /// the public constructor [`detect`] and the internal native selector install an
    /// arch kernel exclusively on a CPU where runtime detection confirmed it.
    ///
    /// # Panics
    ///
    /// If `y`, `cb` or `cr` holds fewer than `width` samples, if `rgb` holds
    /// fewer than `width * 3` bytes, or if `width * 3` overflows `usize`.
    ///
    /// Panicking rather than returning a `Result` matches what the scalar
    /// kernel already does on the same inputs, where the slice indexing panics.
    #[inline]
    #[track_caller]
    pub fn ycbcr_to_rgb_row(&self, y: &[u8], cb: &[u8], cr: &[u8], rgb: &mut [u8], width: usize) {
        const ENTRY: &str = "ycbcr_to_rgb_row";
        require_samples(ENTRY, "y", y.len(), width);
        require_samples(ENTRY, "cb", cb.len(), width);
        require_samples(ENTRY, "cr", cr.len(), width);
        require_bytes(ENTRY, "rgb", rgb.len(), width, RGB_BYTES_PER_PIXEL);

        (self.ycbcr_to_rgb_row)(y, cb, cr, rgb, width)
    }

    /// Fancy horizontal 2x upsample, one row, with the kernel's length
    /// precondition checked first.
    ///
    /// # Panics
    ///
    /// If `input` holds fewer than `in_width` samples, if `output` holds fewer
    /// than `in_width * 2` bytes, or if `in_width * 2` overflows `usize`.
    #[inline]
    #[track_caller]
    pub fn fancy_upsample_h2v1(&self, input: &[u8], in_width: usize, output: &mut [u8]) {
        const ENTRY: &str = "fancy_upsample_h2v1";
        require_samples(ENTRY, "input", input.len(), in_width);
        require_bytes(ENTRY, "output", output.len(), in_width, 2);

        (self.fancy_upsample_h2v1)(input, in_width, output)
    }
}

/// Pre-computed quantization divisor table with adaptive-precision reciprocals.
///
/// Uses C libjpeg-turbo's `compute_reciprocal` algorithm for exact results:
/// reciprocal precision adapts per-element, with a correction factor and
/// per-element variable shift to match true integer division.
///
/// The NEON path uses `reciprocals`, `corrections`, `shifts` to avoid scalar division.
/// The AVX2 path uses `reciprocals`, `corrections`, `scales` (two `mulhi` ops, matching C).
/// The scalar path ignores these and divides directly using `divisors`.
pub struct QuantDivisors {
    /// Divisor values (quant × 8, matching FDCT output scaling).
    pub divisors: [u16; 64],
    /// Adaptive-precision reciprocals (see `compute_reciprocal`).
    pub reciprocals: [u16; 64],
    /// Correction factors: divisor/2, adjusted +1 when reciprocal was rounded down.
    pub corrections: [u16; 64],
    /// Per-element right-shift amounts: `r - 16` where `r = 16 + flss(divisor) - 1`.
    pub shifts: [i16; 64],
    /// Scale factors for AVX2: `1 << (32 - r)`, replacing per-element shift with a
    /// second `pmulhuw`. Matches C libjpeg-turbo's SCALE table in jcdctmgr.c.
    pub scales: [u16; 64],
    /// Divisors re-arranged in zigzag scan order for fused quantize+reorder.
    pub divisors_zigzag: [u16; 64],
    /// Reciprocals re-arranged in zigzag scan order.
    pub reciprocals_zigzag: [u16; 64],
    /// Corrections re-arranged in zigzag scan order.
    pub corrections_zigzag: [u16; 64],
    /// Shifts re-arranged in zigzag scan order.
    pub shifts_zigzag: [i16; 64],
    /// Scales re-arranged in zigzag scan order.
    pub scales_zigzag: [u16; 64],
    /// Float divisors matching C `jcdctmgr.c` `forward_DCT_float`:
    /// `1 / (quant[i] * aanscale[row] * aanscale[col] * 8)`. Paired with the
    /// raw float FDCT (no AA&N rescale) and `quantize_float` to reproduce
    /// `cjpeg -dct float` byte-for-byte.
    pub float_divisors: [f32; 64],
    /// Float divisors re-arranged in zigzag scan order so the float quant
    /// step can fuse zigzag reorder.
    pub float_divisors_zigzag: [f32; 64],
}

/// Transforms and quantizes blocks that lie side by side in a plane.
///
/// `samples` is the plane from the first sample of the first block on and
/// `stride` the distance of two rows. `output` gets the coefficients of each
/// block in zigzag order. A kernel of this type checks the lengths itself and
/// panics if the plane ends inside a block.
pub(crate) type BlockRowKernel =
    fn(samples: &[u8], stride: usize, quant: &QuantDivisors, output: &mut [[i16; 64]]);

/// The [`BlockRowKernel`]s that this build and CPU have for one transform.
///
/// The names say how many columns and rows of the plane make one sample of a
/// block. Their average is rounded as in `jcsample.c`.
#[derive(Clone, Copy, Default)]
pub(crate) struct BlockRowKernels {
    pub(crate) h1v1: Option<BlockRowKernel>,
    pub(crate) h2v1: Option<BlockRowKernel>,
    pub(crate) h2v2: Option<BlockRowKernel>,
}

/// The first `N` samples of `LINES` lines of a plane, `stride` apart.
///
/// # Panics
///
/// When `samples` ends before the last of them.
#[allow(dead_code)] // Only vector kernels use it, and not every build has some.
#[inline(always)]
pub(crate) fn block_lines<const N: usize, const LINES: usize>(
    samples: &[u8],
    stride: usize,
) -> [&[u8; N]; LINES] {
    let end: Option<usize> = (LINES - 1)
        .checked_mul(stride)
        .and_then(|last| last.checked_add(N));
    assert!(
        end.is_some_and(|end| end <= samples.len()),
        "the plane ends inside a block"
    );
    core::array::from_fn(|line| {
        // SAFETY: `line` is below `LINES`, so the `N` samples from
        // `line * stride` on end at `end` at the latest, which lies inside
        // `samples` (checked above).
        unsafe { &*samples.as_ptr().add(line * stride).cast::<[u8; N]>() }
    })
}

/// Function-pointer dispatch table for SIMD-accelerated encode operations.
///
/// Field visibility follows the same rule as [`SimdRoutines`]: `fdct_quantize`
/// and `fdct_float_quantize` are `pub` because their parameters are fixed-size
/// arrays, `rgb_to_ycbcr_row` is `pub(crate)` because its safety depends on
/// `width` agreeing with four slice lengths (P4-135, #474).
pub struct EncoderSimdRoutines {
    /// RGB → YCbCr color conversion, one row.
    /// Only handles interleaved RGB (3 bytes/pixel).
    ///
    /// Crate-private: `rgb` must hold at least `width * 3` bytes and `y`, `cb`,
    /// `cr` at least `width` samples each. Call
    /// [`EncoderSimdRoutines::rgb_to_ycbcr_row()`] to have that checked.
    #[allow(clippy::type_complexity)]
    pub(crate) rgb_to_ycbcr_row:
        fn(rgb: &[u8], y: &mut [u8], cb: &mut [u8], cr: &mut [u8], width: usize),

    /// Combined FDCT (islow) + quantize + zigzag reorder for one 8×8 block.
    /// `input` is modified in-place by FDCT (caller must not read after call).
    /// `quant` contains pre-scaled divisors and reciprocals.
    /// Output is in zigzag scan order, ready for Huffman encoding.
    pub fdct_quantize: fn(input: &mut [i16; 64], quant: &QuantDivisors, output: &mut [i16; 64]),

    /// Combined FDCT (**float**, `DctMethod::Float`) + quantize + zigzag
    /// reorder for one 8×8 block; same contract as [`Self::fdct_quantize`]
    /// but for the `cjpeg -dct float` transform, paired with
    /// [`QuantDivisors::float_divisors`].
    ///
    /// A vector kernel on x86_64 with AVX2 and FMA. With FMA alone it is the
    /// FMA-compiled twin of the scalar kernel, chosen here once per kernel set
    /// rather than per block (P4-133, #464), and elsewhere the scalar kernel
    /// (P4-187).
    pub fdct_float_quantize:
        fn(input: &mut [i16; 64], quant: &QuantDivisors, output: &mut [i16; 64]),

    /// [`Self::fdct_quantize`] with the fast transform (`DctMethod::IsFast`)
    /// and divisors that were made for it.
    pub(crate) fdct_ifast_quantize:
        fn(input: &mut [i16; 64], quant: &QuantDivisors, output: &mut [i16; 64]),

    /// The kernels that read blocks straight from a plane.
    pub(crate) block_rows: fn(method: DctMethod) -> BlockRowKernels,
}

impl EncoderSimdRoutines {
    /// RGB → YCbCr color conversion, one row, with the kernel's length
    /// precondition checked first.
    ///
    /// As with [`SimdRoutines::ycbcr_to_rgb_row()`], the CPU-feature half of the
    /// precondition is discharged by construction. The public constructor
    /// [`detect_encoder`] and the internal native selector install an arch
    /// kernel only where runtime detection confirmed the feature.
    ///
    /// # Panics
    ///
    /// If `rgb` holds fewer than `width * 3` bytes, if `y`, `cb` or `cr` holds
    /// fewer than `width` samples, or if `width * 3` overflows `usize`.
    #[inline]
    #[track_caller]
    pub fn rgb_to_ycbcr_row(
        &self,
        rgb: &[u8],
        y: &mut [u8],
        cb: &mut [u8],
        cr: &mut [u8],
        width: usize,
    ) {
        const ENTRY: &str = "rgb_to_ycbcr_row";
        require_bytes(ENTRY, "rgb", rgb.len(), width, RGB_BYTES_PER_PIXEL);
        require_samples(ENTRY, "y", y.len(), width);
        require_samples(ENTRY, "cb", cb.len(), width);
        require_samples(ENTRY, "cr", cr.len(), width);

        (self.rgb_to_ycbcr_row)(rgb, y, cb, cr, width)
    }
}

/// Detect available SIMD features and return the best dispatch table.
///
/// On non-Wasm targets with `std`, `JSIMD_FORCENONE=1` selects a scalar table.
pub fn detect() -> SimdRoutines {
    if scalar_requested() {
        return scalar::routines();
    }
    detect_native()
}

// Standalone YUV needs this decision for kernels outside the routine table
// as well. Sample the override once per image, never in a row loop.
pub(crate) fn scalar_requested() -> bool {
    #[cfg(all(feature = "std", not(target_arch = "wasm32")))]
    {
        std::env::var("JSIMD_FORCENONE").ok().as_deref() == Some("1")
    }
    #[cfg(not(all(feature = "std", not(target_arch = "wasm32"))))]
    {
        false
    }
}

pub(crate) fn detect_native() -> SimdRoutines {
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    {
        return aarch64::routines();
    }

    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    {
        return x86_64::routines();
    }

    #[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
    {
        return wasm32::routines();
    }

    #[allow(unreachable_code)]
    scalar::routines()
}

/// IDCT (ISLOW) one 8x8 block straight into `dst`, rows `stride` apart, with
/// the build's strided SIMD kernel. Returns `false`, having written nothing,
/// when this build or CPU has no strided kernel, when `stride` is below 8, or
/// when `dst` is shorter than the block's `7 * stride + 8` bytes; the caller
/// then takes its safe path.
///
/// This is the decoder's single raw-pointer IDCT store. Both callers
/// (`Decoder::idct_block_with_layout` and `ProgressiveDecoder::idct_block_into`)
/// can use this for 8x8 ISLOW blocks. The stack block and row copy measured
/// 8-17% slower on store-bound paths. A known DC-only baseline block can
/// instead use a safe uniform fill (#793).
#[inline(always)]
pub(crate) fn idct_islow_8x8_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    dst: &mut [u8],
    stride: usize,
) -> bool {
    let span: Option<usize> = stride.checked_mul(7).and_then(|bytes| bytes.checked_add(8));
    if stride < 8 || span.is_none_or(|span| dst.len() < span) {
        return false;
    }
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let output: *mut u8 = dst.as_mut_ptr();
        // SAFETY: `dst` holds at least `7 * stride + 8` writable bytes
        // (checked above), the footprint each strided ISLOW kernel writes.
        // NEON is mandatory on aarch64. On x86_64, `cpu_has!` detects AVX2 /
        // SSE2 at runtime with `std`, and without `std` reports whether the
        // build enables the feature, so either way a kernel runs only where
        // its instructions exist.
        unsafe {
            #[cfg(target_arch = "aarch64")]
            {
                aarch64::idct::neon_idct_islow_strided(coeffs, quant, output, stride);
                return true;
            }
            #[cfg(target_arch = "x86_64")]
            {
                if crate::cpu_has!("avx2") {
                    x86_64::avx2_idct::avx2_idct_islow_strided(coeffs, quant, output, stride);
                    return true;
                }
                if crate::cpu_has!("sse2") {
                    x86_64::idct::sse2_idct_islow_strided(coeffs, quant, output, stride);
                    return true;
                }
            }
        }
    }
    #[allow(unreachable_code)]
    {
        let _ = (coeffs, quant, dst);
        false
    }
}

/// [`idct_islow_8x8_strided`] for the fast method (`DctMethod::IsFast`).
#[inline(always)]
pub(crate) fn idct_ifast_8x8_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    dst: &mut [u8],
    stride: usize,
) -> bool {
    let span: Option<usize> = stride.checked_mul(7).and_then(|bytes| bytes.checked_add(8));
    if stride < 8 || span.is_none_or(|span| dst.len() < span) {
        return false;
    }
    #[cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        #[cfg(target_arch = "aarch64")]
        use aarch64::idct_fast::idct_ifast_strided;
        #[cfg(target_arch = "x86_64")]
        use x86_64::idct_fast::idct_ifast_strided;
        // SAFETY: `dst` holds at least `7 * stride + 8` writable bytes (checked
        // above), and `stride` is at least 8.
        unsafe { idct_ifast_strided(coeffs, quant, dst.as_mut_ptr(), stride) };
        return true;
    }
    #[allow(unreachable_code)]
    {
        let _ = (coeffs, quant, dst);
        false
    }
}

/// IDCT one block at half size (4x4) straight into `dst`, rows `stride`
/// apart, with the build's kernel. Returns `false`, having written nothing,
/// when there is none, when `stride` is below 4, or when `dst` is shorter than
/// the block's `3 * stride + 4` bytes; the caller then takes its safe path.
///
/// libjpeg has one DCT method for the reduced sizes, so this does not depend
/// on the decoder's `DctMethod` (`jddctmgr.c`).
/// Nor does it look at `JSIMD_FORCENONE`, like the 8x8 kernel above.
#[inline(always)]
pub(crate) fn idct_4x4_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    dst: &mut [u8],
    stride: usize,
) -> bool {
    let span: Option<usize> = stride.checked_mul(3).and_then(|bytes| bytes.checked_add(4));
    if stride < 4 || span.is_none_or(|span| dst.len() < span) {
        return false;
    }
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ))]
    {
        let output: *mut u8 = dst.as_mut_ptr();
        // SAFETY: `dst` holds at least `3 * stride + 4` writable bytes
        // (checked above), the footprint of every 4x4 kernel. NEON is
        // mandatory on aarch64 and SSE2 on x86_64; `cpu_has!` detects AVX2;
        // the wasm32 arm exists only in builds that enable simd128.
        unsafe {
            #[cfg(target_arch = "aarch64")]
            aarch64::idct_scaled::neon_idct_4x4_strided(coeffs, quant, output, stride);
            #[cfg(target_arch = "x86_64")]
            if crate::cpu_has!("avx2") {
                x86_64::idct_scaled::avx2_idct_4x4_strided(coeffs, quant, output, stride);
            } else {
                x86_64::idct_scaled::sse2_idct_4x4_strided(coeffs, quant, output, stride);
            }
            #[cfg(target_arch = "wasm32")]
            wasm32::idct_scaled::wasm_idct_4x4_strided(coeffs, quant, output, stride);
        }
        return true;
    }
    #[allow(unreachable_code)]
    {
        let _ = (coeffs, quant, dst);
        false
    }
}

/// IDCT one block at quarter size (2x2) straight into `dst`, rows `stride`
/// apart, with the build's kernel. Returns `false`, having written nothing,
/// when there is none, when `stride` is below 2, or when `dst` is shorter than
/// the block's `stride + 2` bytes; the caller then takes its safe path.
/// `DctMethod` and `JSIMD_FORCENONE` make no difference here either.
#[inline(always)]
pub(crate) fn idct_2x2_strided(
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    dst: &mut [u8],
    stride: usize,
) -> bool {
    if stride < 2 || stride.checked_add(2).is_none_or(|span| dst.len() < span) {
        return false;
    }
    #[cfg(all(
        feature = "simd",
        any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ))]
    {
        let output: *mut u8 = dst.as_mut_ptr();
        // SAFETY: `dst` holds at least `stride + 2` writable bytes (checked
        // above), the footprint of every 2x2 kernel. NEON is mandatory on
        // aarch64 and SSE2 on x86_64; the wasm32 arm exists only in builds
        // that enable simd128.
        unsafe {
            #[cfg(target_arch = "aarch64")]
            aarch64::idct_scaled::neon_idct_2x2_strided(coeffs, quant, output, stride);
            #[cfg(target_arch = "x86_64")]
            x86_64::idct_scaled::sse2_idct_2x2_strided(coeffs, quant, output, stride);
            #[cfg(target_arch = "wasm32")]
            wasm32::idct_scaled::wasm_idct_2x2_strided(coeffs, quant, output, stride);
        }
        return true;
    }
    #[allow(unreachable_code)]
    {
        let _ = (coeffs, quant, dst);
        false
    }
}

/// Detect available SIMD features and return the best encoder dispatch table.
pub fn detect_encoder() -> EncoderSimdRoutines {
    if scalar_requested() {
        return scalar::encoder_routines();
    }
    detect_encoder_native()
}

pub(crate) fn detect_encoder_native() -> EncoderSimdRoutines {
    #[cfg(all(target_arch = "aarch64", feature = "simd"))]
    {
        return aarch64::encoder_routines();
    }

    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    {
        return x86_64::encoder_routines();
    }

    #[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
    {
        return wasm32::encoder_routines();
    }

    #[allow(unreachable_code)]
    scalar::encoder_routines()
}

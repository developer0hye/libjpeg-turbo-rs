//! P4-191 (#609): the precondition edges of SIMD kernels that take a raw
//! destination or that trust a caller-sized slice, driven *directly* so a
//! native sanitizer sees the exact footprint.
//!
//! Miri never interprets anything under `src/simd/` (its `--lib` step skips
//! `simd::` and builds with the `simd` feature off), so for the x86_64 kernels
//! here the only memory checker is the `asan` job in
//! `.github/workflows/sanitizers.yml` (its `ubsan` twin's `-Z ub-checks` does
//! not see an overrun), which runs every lib unit test on an x86_64 AVX2
//! runner. The NEON arm has no CI memory checker: it runs uninstrumented on
//! the aarch64 legs, where only the canary comparison catches an overrun.
//! Production callers reach these kernels only with comfortably sized planes,
//! which is why the dispatch-level suites never put
//! a footprint flush against the end of an allocation. These tests do: each
//! destination is a heap allocation of *exactly* the documented footprint, so
//! one byte too many is a heap-buffer-overflow under ASan, and a canary-padded
//! twin catches the same defect on legs without a sanitizer (and catches a
//! short-stride write *inside* the footprint, which ASan cannot see). The AVX2
//! color kernels store with `asm!`, which ASan does not see either: for those
//! only the canaries catch an overrun.
//!
//! Every module in the codebase whose name ends `kernel_bounds_tests` is
//! selected by the `sanitizers.yml` coverage step; keep the suffix when moving
//! a test.

#![cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]

use core::num::Wrapping;

#[cfg(target_arch = "x86_64")]
use crate::common::types::PixelFormat;
use crate::decode::idct_scaled::{idct_2x2, idct_4x4};
use crate::simd::scalar;
use crate::simd::simd_parity_tests::{random_coeffs, random_quant, Mulberry32};

/// The signature every strided IDCT kernel shares.
type StridedIdct = unsafe fn(&[i16; 64], &[u16; 64], *mut u8, usize);

/// Row strides for the strided IDCT writes of `size` rows: the contiguous
/// minimum, odd strides that misalign every row after the first, a power of
/// two, and a plane-width stride.
fn strides(size: usize) -> [usize; 7] {
    [size, size + 1, 13, 16, 17, 64, 641]
}

/// Canary bytes. Two of them, because a stray write that happens to store the
/// canary's own value is invisible against that canary.
const CANARIES: [u8; 2] = [0xA5, 0x5A];

/// Bytes of canary in front of and behind the footprint in the padded buffer.
const MARGIN: usize = 32;

/// Bytes a strided write of `size` rows may touch: the rows start `stride`
/// apart and the last one ends `size` bytes in, the `7 * stride + 8`,
/// `3 * stride + 4` or `stride + 2` every kernel documents.
fn strided_footprint(size: usize, stride: usize) -> usize {
    (size - 1) * stride + size
}

/// The scalar kernel's `size * size` pixels.
fn scalar_block(size: usize, coeffs: &[i16; 64], quant: &[u16; 64]) -> Vec<u8> {
    let mut block: Vec<u8> = vec![0u8; size * size];
    match size {
        8 => scalar::scalar_idct_islow(coeffs, quant, block[..].as_mut().try_into().unwrap()),
        4 => idct_4x4(coeffs, quant, block[..].as_mut().try_into().unwrap()),
        2 => idct_2x2(coeffs, quant, block[..].as_mut().try_into().unwrap()),
        _ => unreachable!("no strided kernel writes {size} rows"),
    }
    block
}

/// The samples that the fast inverse DCT of this architecture gives,
/// `jidctfst-sse2.asm` or `jidctfst-neon.c`, one word at a time.
fn fast_block(coeffs: &[i16; 64], quant: &[u16; 64]) -> Vec<u8> {
    const IS_X86: bool = cfg!(target_arch = "x86_64");
    /// `x` times `times_256 / 256`, rounded down. `pmulhw` takes `x` shifted by
    /// 2, which leaves 14 bits of it.
    fn product(x: Wrapping<i16>, times_256: i32) -> Wrapping<i16> {
        let x: i32 = if IS_X86 {
            i32::from(x.0 << 2) >> 2
        } else {
            i32::from(x.0)
        };
        Wrapping(((x * times_256) >> 8) as i16)
    }
    /// The same for 1 to 2 times `x`. `sqdmulh` multiplies by the fraction.
    fn times(x: Wrapping<i16>, times_256: i32) -> Wrapping<i16> {
        if IS_X86 {
            product(x, times_256)
        } else {
            product(x, times_256 - 256) + x
        }
    }
    fn times_minus_2_613(x: Wrapping<i16>) -> Wrapping<i16> {
        if IS_X86 {
            product(x, 256 - 669) - x
        } else {
            product(-x, 669 - 512) - x - x
        }
    }
    fn pass([s0, s1, s2, s3, s4, s5, s6, s7]: [Wrapping<i16>; 8]) -> [Wrapping<i16>; 8] {
        let tmp13 = s2 + s6;
        let tmp12 = times(s2 - s6, 362) - tmp13;
        let (e0, e3) = (s0 + s4 + tmp13, s0 + s4 - tmp13);
        let (e1, e2) = (s0 - s4 + tmp12, s0 - s4 - tmp12);
        let (z13, z10, z11, z12) = (s5 + s3, s5 - s3, s1 + s7, s1 - s7);
        let z5 = times(z10 + z12, 473);
        let o7 = z11 + z13;
        let o6 = times_minus_2_613(z10) + z5 - o7;
        let o5 = times(z11 - z13, 362) - o6;
        let o4 = times(z12, 277) - z5 + o5;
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
    let input: [Wrapping<i16>; 64] = core::array::from_fn(|i| {
        let step: i32 = (i32::from(quant[i]) * crate::decode::idct::AANSCALES[i] + (1 << 11)) >> 12;
        Wrapping(coeffs[i]) * Wrapping(step as i16)
    });
    let columns: [[Wrapping<i16>; 8]; 8] =
        core::array::from_fn(|column| pass(core::array::from_fn(|row| input[8 * row + column])));
    (0..8)
        .flat_map(|row| pass(core::array::from_fn(|column| columns[column][row])))
        .map(|word| ((word.0 >> 5).clamp(-128, 127) + 128) as u8)
        .collect()
}

/// Run one strided kernel twice — into an allocation of exactly the footprint
/// and into a canary-padded buffer — and assert its pixels are the `expected`
/// ones while every byte outside them is untouched.
///
/// The exact allocation goes first so that, under ASan, a store past the last
/// row is reported as the heap-buffer-overflow it is rather than pre-empted by
/// the padded buffer's canary assertion; without ASan such a store is invisible
/// there, and the padded buffer's trailing canaries report it instead.
fn assert_strided_idct_writes(
    expected: &[u8],
    kernel_name: &str,
    kernel: StridedIdct,
    size: usize,
    coeffs: &[i16; 64],
    quant: &[u16; 64],
    stride: usize,
    case: &str,
) {
    let footprint: usize = strided_footprint(size, stride);
    // The pixel a footprint offset must hold, or `None` for an inter-row gap.
    let pixel_at = |offset: usize| -> Option<u8> {
        (offset % stride < size).then(|| expected[(offset / stride) * size + offset % stride])
    };

    for canary in CANARIES {
        let mut exact: Vec<u8> = vec![canary; footprint];
        // SAFETY: exactly the documented footprint in writable bytes; the CPU
        // feature was checked by the caller.
        unsafe {
            kernel(coeffs, quant, exact.as_mut_ptr(), stride);
        }
        for (offset, &byte) in exact.iter().enumerate() {
            assert_eq!(
                byte,
                pixel_at(offset).unwrap_or(canary),
                "{kernel_name} stride={stride} {case} canary={canary:#04x}: exact byte {offset}"
            );
        }

        let mut padded: Vec<u8> = vec![canary; MARGIN + footprint + MARGIN];
        // SAFETY: the pointer at `MARGIN` has `footprint + MARGIN` writable
        // bytes behind it, more than the footprint required.
        unsafe {
            kernel(coeffs, quant, padded.as_mut_ptr().add(MARGIN), stride);
        }
        for (index, &byte) in padded.iter().enumerate() {
            let want: u8 = index
                .checked_sub(MARGIN)
                .filter(|&offset| offset < footprint)
                .and_then(pixel_at)
                .unwrap_or(canary);
            assert_eq!(
                byte, want,
                "{kernel_name} stride={stride} {case} canary={canary:#04x}: padded byte {index}"
            );
        }
    }
}

/// Drive one strided kernel across every stride with random blocks, DC-only
/// blocks (coefficients in row 0 alone have a code path of their own in the
/// AVX2 core) and the all-zero block.
fn sweep_strided_idct(kernel_name: &str, kernel: StridedIdct, size: usize, seed: u32) {
    let mut rng: Mulberry32 = Mulberry32::new(seed);
    for stride in strides(size) {
        for iteration in 0..48 {
            let coeffs: [i16; 64] = random_coeffs(&mut rng);
            let quant: [u16; 64] = random_quant(&mut rng);
            let case: String = format!("random#{iteration}");
            assert_strided_idct_writes(
                &scalar_block(size, &coeffs, &quant),
                kernel_name,
                kernel,
                size,
                &coeffs,
                &quant,
                stride,
                &case,
            );
        }
        for dc in [-128i16, -37, 0, 1, 64, 127] {
            let mut coeffs: [i16; 64] = [0i16; 64];
            coeffs[0] = dc;
            let quant: [u16; 64] = [8u16; 64];
            let case: String = format!("dc-only {dc}");
            assert_strided_idct_writes(
                &scalar_block(size, &coeffs, &quant),
                kernel_name,
                kernel,
                size,
                &coeffs,
                &quant,
                stride,
                &case,
            );
        }
    }
}

/// P4-191 criterion 4: the strided islow IDCT writes land in place for every
/// backend this host has, with nothing written outside `7 * stride + 8`.
///
/// `sse2_idct_islow_strided` is otherwise reached only on the emulated Nehalem
/// leg (every other x86_64 runner dispatches to AVX2), and no test passed
/// `neon_` / `avx2_idct_islow_strided` a stride other than the decoder's.
///
/// Discrimination, measured 2026-10-07 on an aarch64 host by mutating the NEON
/// kernel and restoring it:
///
/// * passing `8` instead of `stride` to `neon_idct_islow_core` fails the exact
///   allocation's check at `stride=9 random#0`, byte 8 (an inter-row gap);
/// * widening the DC-only fill's row store from `vst1_u8` to a 16-byte
///   `vst1q_u8` is, under `-Z sanitizer=address`, a heap-buffer-overflow
///   ("WRITE of size 16 … 0 bytes after 64-byte region", `stride=8`), and
///   without a sanitizer fails the padded check at the first trailing canary
///   (`stride=8 dc-only -128`, padded byte 96).
///
/// The SSE2 and AVX2 arms run the same body on the x86_64 sanitizer legs; this
/// host cannot execute x86_64 code, so they were not mutated locally.
#[test]
fn strided_islow_idct_writes_exactly_its_footprint() {
    #[cfg(target_arch = "aarch64")]
    {
        sweep_strided_idct(
            "neon_idct_islow_strided",
            crate::simd::aarch64::idct::neon_idct_islow_strided,
            8,
            0xB0B0_0001,
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SSE2 is part of the x86_64 baseline, so this arm always runs here.
        assert!(
            is_x86_feature_detected!("sse2"),
            "x86_64 without SSE2 is not a target this crate supports"
        );
        sweep_strided_idct(
            "sse2_idct_islow_strided",
            crate::simd::x86_64::idct::sse2_idct_islow_strided,
            8,
            0xB0B0_0002,
        );
        if is_x86_feature_detected!("avx2") {
            sweep_strided_idct(
                "avx2_idct_islow_strided",
                crate::simd::x86_64::avx2_idct::avx2_idct_islow_strided,
                8,
                0xB0B0_0003,
            );
        } else {
            eprintln!("NOTE: no AVX2 on this host; avx2_idct_islow_strided not exercised");
        }
    }
}

/// P4-71: the same for the reduced sizes, whose kernels write rows of 4 or 2
/// bytes from wider registers.
#[test]
fn strided_reduced_idct_writes_exactly_its_footprint() {
    #[cfg(target_arch = "aarch64")]
    {
        use crate::simd::aarch64::idct_scaled::{neon_idct_2x2_strided, neon_idct_4x4_strided};
        sweep_strided_idct(
            "neon_idct_4x4_strided",
            neon_idct_4x4_strided,
            4,
            0xB0B0_0005,
        );
        sweep_strided_idct(
            "neon_idct_2x2_strided",
            neon_idct_2x2_strided,
            2,
            0xB0B0_0006,
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        use crate::simd::x86_64::idct_scaled::{
            avx2_idct_4x4_strided, sse2_idct_2x2_strided, sse2_idct_4x4_strided,
        };
        sweep_strided_idct(
            "sse2_idct_4x4_strided",
            sse2_idct_4x4_strided,
            4,
            0xB0B0_0007,
        );
        sweep_strided_idct(
            "sse2_idct_2x2_strided",
            sse2_idct_2x2_strided,
            2,
            0xB0B0_0008,
        );
        if is_x86_feature_detected!("avx2") {
            sweep_strided_idct(
                "avx2_idct_4x4_strided",
                avx2_idct_4x4_strided,
                4,
                0xB0B0_0009,
            );
        } else {
            eprintln!("NOTE: no AVX2 on this host; avx2_idct_4x4_strided not exercised");
        }
    }
}

/// The fast kernels give the samples of [`fast_block`] in place, for blocks that
/// take each of their ways and for values of every size, also where words wrap.
///
/// `cross_check_fast_idct.rs` compares the same with `djpeg`, but on a processor
/// with AVX2 it does not reach the SSE2 form.
#[test]
fn strided_fast_idct_writes_exactly_its_footprint() {
    #[cfg(target_arch = "aarch64")]
    use crate::simd::aarch64::idct_fast;
    #[cfg(target_arch = "x86_64")]
    use crate::simd::x86_64::idct_fast;
    let kernels: &[(&str, StridedIdct)] = &[
        ("this processor's", idct_fast::idct_ifast_strided),
        #[cfg(target_arch = "x86_64")]
        ("SSE2", idct_fast::sse2_idct_ifast_strided),
    ];

    let is_corner = |at: usize| at / 8 < 4 && at % 8 < 4;
    type Places<'a> = Box<dyn Fn(usize) -> bool + 'a>;
    let mut rng: Mulberry32 = Mulberry32::new(0xB0B0_0011);
    let strides: [usize; 7] = strides(8);
    for one in 0..64 {
        let kinds: [(&str, i16, Places); 5] = [
            ("one coefficient", 1, Box::new(|at| at == one)),
            // Whoever looks for zeros has to look at both bytes.
            ("one multiple of 256", 256, Box::new(|at| at == one)),
            ("the DC and one", 1, Box::new(|at| at == 0 || at == one)),
            (
                "the corner and one",
                1,
                Box::new(|at| is_corner(at) || at == one),
            ),
            ("all", 1, Box::new(|_| true)),
        ];
        for (kind, unit, is_set) in kinds {
            let magnitude: u32 = rng.next_u32() % 16;
            let largest_step: u32 = [8, 255, 65_535][rng.next_u32() as usize % 3];
            let coeffs: [i16; 64] = core::array::from_fn(|at| {
                let value: i16 = (rng.next_u32() as i16 >> magnitude) / unit * unit;
                // 0 for one of 32 values that should be there would hide its way.
                [0, if value == 0 { unit } else { value }][usize::from(is_set(at))]
            });
            let quant: [u16; 64] =
                core::array::from_fn(|_| (1 + rng.next_u32() % largest_step) as u16);
            let expected: Vec<u8> = fast_block(&coeffs, &quant);
            let case: String = format!("{kind} at {one}: {coeffs:?} times {quant:?}");
            let stride: usize = strides[one % strides.len()];
            for &(name, kernel) in kernels {
                assert_strided_idct_writes(
                    &expected, name, kernel, 8, &coeffs, &quant, stride, &case,
                );
            }
            let mut block: [u8; 64] = [0; 64];
            idct_fast::idct_ifast(&coeffs, &quant, &mut block);
            assert_eq!(block[..], expected[..], "safe form, {case}");
        }
    }
}

/// The signature of the safe entry points for strided SIMD stores.
type StridedDispatch = fn(&[i16; 64], &[u16; 64], &mut [u8], usize) -> bool;

/// The samples that an entry point has to store.
type Reference = fn(&[i16; 64], &[u16; 64]) -> Vec<u8>;

/// `simd::idct_islow_8x8_strided`, `idct_ifast_8x8_strided`, `idct_4x4_strided`
/// and `idct_2x2_strided`, the safe entry points for strided SIMD stores, write
/// the same block as their reference into a destination of exactly the
/// footprint, and refuse (returning `false`, writing nothing) a destination one
/// byte short, a stride below the block size, or a stride whose footprint
/// overflows `usize`, so no safe caller can hand a strided kernel less than its
/// documented footprint.
#[test]
fn strided_islow_dispatch_checks_the_footprint_before_any_kernel() {
    let entry_points: [(usize, Reference, StridedDispatch); 4] = [
        (
            8,
            |c, q| scalar_block(8, c, q),
            |c, q, d, s| crate::simd::idct_islow_8x8_strided(c, q, d, s),
        ),
        (8, fast_block, |c, q, d, s| {
            crate::simd::idct_ifast_8x8_strided(c, q, d, s)
        }),
        (
            4,
            |c, q| scalar_block(4, c, q),
            |c, q, d, s| crate::simd::idct_4x4_strided(c, q, d, s),
        ),
        (
            2,
            |c, q| scalar_block(2, c, q),
            |c, q, d, s| crate::simd::idct_2x2_strided(c, q, d, s),
        ),
    ];
    let mut rng: Mulberry32 = Mulberry32::new(0xB0B0_0004);
    for (size, reference, idct) in entry_points {
        let coeffs: [i16; 64] = random_coeffs(&mut rng);
        let quant: [u16; 64] = random_quant(&mut rng);
        let expected: Vec<u8> = reference(&coeffs, &quant);
        for stride in strides(size) {
            let footprint: usize = strided_footprint(size, stride);
            for canary in CANARIES {
                let mut exact: Vec<u8> = vec![canary; footprint];
                assert!(
                    idct(&coeffs, &quant, &mut exact, stride),
                    "size={size} stride={stride}: this build has a strided kernel"
                );
                for (offset, &byte) in exact.iter().enumerate() {
                    let want: u8 = if offset % stride < size {
                        expected[(offset / stride) * size + offset % stride]
                    } else {
                        canary
                    };
                    assert_eq!(
                        byte, want,
                        "size={size} stride={stride} canary={canary:#04x}: byte {offset}"
                    );
                }

                let mut short: Vec<u8> = vec![canary; footprint - 1];
                assert!(!idct(&coeffs, &quant, &mut short, stride));
                assert!(
                    short.iter().all(|&b| b == canary),
                    "size={size} stride={stride}: short dst written"
                );
            }
        }
        // The smallest stride whose footprint overflows. For size 8 the
        // unchecked span would wrap to 13 and this 64-byte destination would
        // pass.
        let mut small: Vec<u8> = vec![0xA5; 64];
        let overflowing: usize = (usize::MAX / (size - 1)).saturating_add(1);
        assert!(!idct(&coeffs, &quant, &mut small, overflowing));
        assert!(
            small.iter().all(|&b| b == 0xA5),
            "size={size}, overflowing stride: dst written"
        );
        let mut roomy: Vec<u8> = vec![0xA5; 256];
        assert!(!idct(&coeffs, &quant, &mut roomy, size - 1));
        assert!(
            roomy.iter().all(|&b| b == 0xA5),
            "size={size}, stride {}: dst written",
            size - 1
        );
    }
}

/// Luma widths for the merged H2V2 checks: one full 32-pixel SIMD step, widths
/// whose last step overlaps the one before, odd widths (the extra right-hand
/// column), and a width whose last step ends flush with the row.
#[cfg(target_arch = "x86_64")]
const MERGED_WIDTHS: [usize; 6] = [32, 33, 47, 63, 64, 97];

/// Random rows sized *exactly* for `width`, so at every even width the last
/// SIMD load and store end at the allocation's end; an odd width leaves one
/// pixel to scalar code.
#[cfg(target_arch = "x86_64")]
fn merged_h2v2_rows(rng: &mut Mulberry32, width: usize) -> [Vec<u8>; 4] {
    use crate::simd::simd_parity_tests::random_plane_u8;

    let chroma: usize = width.div_ceil(2);
    [
        random_plane_u8(rng, width),
        random_plane_u8(rng, width),
        random_plane_u8(rng, chroma),
        random_plane_u8(rng, chroma),
    ]
}

/// P4-191 criterion 5: `avx2_merged_h2v2_ycbcr_to_rgb` with exactly sized
/// rows, including the odd widths `parity_merged_upsample_h2v2` (even widths
/// only) never feeds, matches the scalar reference byte for byte.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_merged_h2v2_exact_rows_match_scalar() {
    use crate::decode::merged_upsample::merged_h2v2_ycbcr_to_rgb;
    use crate::simd::x86_64::avx2_merged::avx2_merged_h2v2_ycbcr_to_rgb;

    if !is_x86_feature_detected!("avx2") {
        eprintln!("NOTE: no AVX2 on this host; the wrapper takes the scalar arm");
    }
    let mut rng: Mulberry32 = Mulberry32::new(0xB0B0_0010);
    for width in MERGED_WIDTHS {
        for _ in 0..8 {
            let [y0, y1, cb, cr] = merged_h2v2_rows(&mut rng, width);
            let mut want0: Vec<u8> = vec![0u8; width * 3];
            let mut want1: Vec<u8> = vec![0u8; width * 3];
            merged_h2v2_ycbcr_to_rgb(&y0, &y1, &cb, &cr, &mut want0, &mut want1, width);
            let mut got0: Vec<u8> = vec![0u8; width * 3];
            let mut got1: Vec<u8> = vec![0u8; width * 3];
            avx2_merged_h2v2_ycbcr_to_rgb(&y0, &y1, &cb, &cr, &mut got0, &mut got1, width);
            assert_eq!(got0, want0, "row 0 at width {width}");
            assert_eq!(got1, want1, "row 1 at width {width}");
        }
    }
}

/// P4-191 criterion 5: a second luma row shorter than `width` must not reach
/// the AVX2 kernel.
///
/// The wrapper cuts all six slices to the lengths that `width` asks for before
/// it chooses a kernel, so a short one panics on every CPU: the safe outcome
/// pinned here. Until 2026-10-07 it checked `y_row0`, `cb_row`, `cr_row` and
/// `rgb_out0` only, and the kernel of that time read `y_row1` by raw pointer:
/// with `width = 32` and a 16-byte `y_row1`, 16 bytes past the allocation.
#[cfg(target_arch = "x86_64")]
#[test]
#[should_panic(expected = "out of range for slice")]
fn avx2_merged_h2v2_short_second_luma_row_is_refused() {
    use crate::simd::x86_64::avx2_merged::avx2_merged_h2v2_ycbcr_to_rgb;

    let width: usize = 32;
    let y0: Vec<u8> = vec![120u8; width];
    let y1_short: Vec<u8> = vec![120u8; width / 2];
    let cb: Vec<u8> = vec![90u8; width / 2];
    let cr: Vec<u8> = vec![170u8; width / 2];
    let mut rgb0: Vec<u8> = vec![0u8; width * 3];
    let mut rgb1: Vec<u8> = vec![0u8; width * 3];
    avx2_merged_h2v2_ycbcr_to_rgb(&y0, &y1_short, &cb, &cr, &mut rgb0, &mut rgb1, width);
}

/// P4-191 criterion 5, the write side: a second output row shorter than
/// `width * 3` must not reach the kernel. The one of 2026-10-07 stored into it
/// by raw pointer: unchecked, `width = 32` with a 48-byte `rgb_out1` wrote 48
/// bytes past the allocation and returned normally.
#[cfg(target_arch = "x86_64")]
#[test]
#[should_panic(expected = "out of range for slice")]
fn avx2_merged_h2v2_short_second_output_row_is_refused() {
    use crate::simd::x86_64::avx2_merged::avx2_merged_h2v2_ycbcr_to_rgb;

    let width: usize = 32;
    let y0: Vec<u8> = vec![120u8; width];
    let y1: Vec<u8> = vec![120u8; width];
    let cb: Vec<u8> = vec![90u8; width / 2];
    let cr: Vec<u8> = vec![170u8; width / 2];
    let mut rgb0: Vec<u8> = vec![0u8; width * 3];
    let mut rgb1_short: Vec<u8> = vec![0u8; width * 3 / 2];
    avx2_merged_h2v2_ycbcr_to_rgb(&y0, &y1, &cb, &cr, &mut rgb0, &mut rgb1_short, width);
}

/// Pixel formats whose AVX2 row kernels store the pixels themselves.
#[cfg(target_arch = "x86_64")]
const PACKED_FORMATS: [PixelFormat; 10] = [
    PixelFormat::Rgb,
    PixelFormat::Bgr,
    PixelFormat::Rgba,
    PixelFormat::Bgra,
    PixelFormat::Rgbx,
    PixelFormat::Bgrx,
    PixelFormat::Argb,
    PixelFormat::Abgr,
    PixelFormat::Xrgb,
    PixelFormat::Xbgr,
];

/// A kernel that writes the pixels of a row, its inputs captured.
#[cfg(target_arch = "x86_64")]
type RowKernel<'a> = Box<dyn FnMut(&mut [u8]) + 'a>;

/// The AVX2 kernels that turn a row of samples into pixels.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq)]
enum RowKind {
    /// Chroma as wide as luma.
    Full,
    /// Chroma of half the width, filtered: 4:2:0 and 4:2:2.
    HalfH2V2,
    HalfH2V1,
    /// Chroma of half the width, repeated; RGB only.
    MergedH2V1,
    MergedH2V2,
    Gray,
}

/// The samples of a row: every plane is a heap allocation of exactly the size
/// that the kernel documents.
#[cfg(target_arch = "x86_64")]
struct RowInput {
    luma: Vec<u8>,
    chroma: [Vec<u8>; 2],
    /// The second nearest rows of 4:2:0.
    far: [Vec<u8>; 2],
    sums: Vec<i16>,
}

#[cfg(target_arch = "x86_64")]
impl RowInput {
    fn new(rng: &mut Mulberry32, kind: RowKind, width: usize) -> Self {
        use crate::simd::{half_chroma_scratch_len, simd_parity_tests::random_plane_u8};
        let columns: usize = match kind {
            RowKind::Full => width,
            _ => width.div_ceil(2),
        };
        // Noise reaches the limits of every channel; the rows of 0 and 255
        // reach the largest and the smallest sums of the filter.
        let mut plane = |len: usize| -> Vec<u8> {
            let mut plane: Vec<u8> = random_plane_u8(rng, len);
            if rng.next_u32().is_multiple_of(3) {
                plane.iter_mut().for_each(|v| *v = (*v >> 7) * 255);
            }
            plane
        };
        Self {
            luma: plane(width),
            chroma: [plane(columns), plane(columns)],
            far: [plane(columns), plane(columns)],
            // What an earlier row left behind must not matter.
            sums: vec![0x7A7A; half_chroma_scratch_len(columns)],
        }
    }

    /// The row by the scalar code, one format at a time from its RGB pixels.
    fn expected(&self, kind: RowKind, format: PixelFormat) -> Vec<u8> {
        use crate::decode::{color, merged_upsample, upsample};
        let width: usize = self.luma.len();
        let columns: usize = self.chroma[0].len();
        let mut rgb: Vec<u8> = vec![0; 3 * width];
        let mut wide: [Vec<u8>; 2] = [vec![0; 2 * columns], vec![0; 2 * columns]];
        match kind {
            RowKind::Gray => {
                for (pixel, &v) in rgb.chunks_exact_mut(3).zip(&self.luma) {
                    pixel.fill(v);
                }
            }
            RowKind::MergedH2V1 | RowKind::MergedH2V2 => {
                merged_upsample::merged_h2v1_ycbcr_to_rgb(
                    &self.luma,
                    &self.chroma[0],
                    &self.chroma[1],
                    &mut rgb,
                    width,
                );
            }
            RowKind::Full | RowKind::HalfH2V2 | RowKind::HalfH2V1 => {
                for ((wide, near), far) in wide.iter_mut().zip(&self.chroma).zip(&self.far) {
                    match kind {
                        RowKind::HalfH2V2 => upsample::fancy_h2v2_row(near, far, wide, columns),
                        RowKind::HalfH2V1 => upsample::fancy_h2v1(near, columns, wide, 2 * columns),
                        _ => wide[..columns].copy_from_slice(near),
                    }
                }
                color::ycbcr_to_rgb_row(&self.luma, &wide[0], &wide[1], &mut rgb, width);
            }
        }
        let bytes: usize = format.bytes_per_pixel();
        let mut out: Vec<u8> = vec![255; bytes * width];
        let offsets: [Option<usize>; 3] = [
            format.red_offset(),
            format.green_offset(),
            format.blue_offset(),
        ];
        for (pixel, rgb) in out.chunks_exact_mut(bytes).zip(rgb.chunks_exact(3)) {
            for (offset, &v) in offsets.iter().zip(rgb) {
                pixel[offset.expect("a format with colors")] = v;
            }
        }
        out
    }

    /// The kernel under test, on these samples.
    fn kernel(&mut self, kind: RowKind, format: PixelFormat) -> RowKernel<'_> {
        use crate::simd::x86_64::{self, avx2_color, avx2_merged};
        let routines: crate::simd::SimdRoutines = x86_64::routines();
        let width: usize = self.luma.len();
        let (y, sums): (&[u8], &mut [i16]) = (&self.luma, &mut self.sums);
        let [cb, cr]: [&[u8]; 2] = [&self.chroma[0], &self.chroma[1]];
        let far: [&[u8]; 2] = [&self.far[0], &self.far[1]];
        match kind {
            RowKind::Full => {
                let convert = match format {
                    PixelFormat::Rgb => avx2_color::avx2_ycbcr_to_rgb_row,
                    PixelFormat::Bgr => avx2_color::avx2_ycbcr_to_bgr_row,
                    PixelFormat::Rgba => avx2_color::avx2_ycbcr_to_rgba_row,
                    PixelFormat::Bgra => avx2_color::avx2_ycbcr_to_bgra_row,
                    PixelFormat::Rgbx => avx2_color::avx2_ycbcr_to_rgbx_row,
                    PixelFormat::Bgrx => avx2_color::avx2_ycbcr_to_bgrx_row,
                    PixelFormat::Argb => avx2_color::avx2_ycbcr_to_argb_row,
                    PixelFormat::Abgr => avx2_color::avx2_ycbcr_to_abgr_row,
                    PixelFormat::Xrgb => avx2_color::avx2_ycbcr_to_xrgb_row,
                    PixelFormat::Xbgr => avx2_color::avx2_ycbcr_to_xbgr_row,
                    _ => unreachable!("not a packed format"),
                };
                Box::new(move |out| convert(y, cb, cr, out, width))
            }
            RowKind::HalfH2V2 | RowKind::HalfH2V1 => {
                let kernel = (routines.half_chroma_row)(format).expect("a kernel");
                let far: Option<[&[u8]; 2]> = (kind == RowKind::HalfH2V2).then_some(far);
                Box::new(move |out| kernel(y, [cb, cr], far, sums, out))
            }
            RowKind::MergedH2V1 => Box::new(move |out| {
                avx2_merged::avx2_merged_h2v1_ycbcr_to_rgb(y, cb, cr, out, width);
            }),
            // Both rows of the pair take the same luma, so both come out alike.
            RowKind::MergedH2V2 => Box::new(move |out| {
                let mut first: Vec<u8> = vec![0; 3 * width];
                avx2_merged::avx2_merged_h2v2_ycbcr_to_rgb(y, y, cb, cr, &mut first, out, width);
                assert_eq!(first, out, "the first row of the pair, width {width}");
            }),
            RowKind::Gray => {
                let kernel = (routines.gray_row)(format).expect("a kernel");
                Box::new(move |out| kernel(y, out))
            }
        }
    }
}

/// The kinds of rows with the formats they serve.
#[cfg(target_arch = "x86_64")]
fn row_kernels() -> Vec<(RowKind, PixelFormat)> {
    let mut kernels: Vec<(RowKind, PixelFormat)> = Vec::new();
    for format in PACKED_FORMATS {
        for kind in [
            RowKind::Full,
            RowKind::HalfH2V2,
            RowKind::HalfH2V1,
            RowKind::Gray,
        ] {
            kernels.push((kind, format));
        }
    }
    kernels.push((RowKind::MergedH2V1, PixelFormat::Rgb));
    kernels.push((RowKind::MergedH2V2, PixelFormat::Rgb));
    kernels
}

/// Every AVX2 row kernel at every width up to 100 equals the scalar code, with
/// samples in allocations of exactly the documented size and pixels in one of
/// exactly the row's size, then between canaries. The canaries matter here:
/// some stores of these kernels are `asm!`, which ASan does not see.
#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_row_kernels_match_scalar_at_every_width() {
    if !is_x86_feature_detected!("avx2") {
        eprintln!("NOTE: no AVX2 on this host; nothing to compare");
        return;
    }
    let mut rng: Mulberry32 = Mulberry32::new(0xB0B0_0011);
    for (kind, format) in row_kernels() {
        // The filter has a rule of its own for one and two columns, which the
        // decoder handles before it asks for a kernel.
        let least: usize = if matches!(kind, RowKind::HalfH2V2 | RowKind::HalfH2V1) {
            5
        } else {
            1
        };
        for width in (least..=100).chain([255, 256, 257]) {
            let mut input: RowInput = RowInput::new(&mut rng, kind, width);
            let want: Vec<u8> = input.expected(kind, format);
            let mut exact: Vec<u8> = vec![0; want.len()];
            input.kernel(kind, format)(&mut exact);
            assert_eq!(exact, want, "{kind:?} to {format:?}, width {width}");
            for canary in CANARIES {
                let mut padded: Vec<u8> = vec![canary; want.len() + 2 * MARGIN];
                input.kernel(kind, format)(&mut padded[MARGIN..][..want.len()]);
                let (front, rest) = padded.split_at(MARGIN);
                let (row, behind) = rest.split_at(want.len());
                assert_eq!(row, want, "{kind:?} to {format:?}, width {width}");
                assert!(
                    front.iter().chain(behind).all(|&b| b == canary),
                    "{kind:?} to {format:?}, width {width}: wrote outside of the row"
                );
            }
        }
    }
}

/// A safe kernel handed a slice one item too short panics before it writes a
/// pixel (P4-135), whichever slice it is, luma excepted.
#[cfg(all(target_arch = "x86_64", panic = "unwind"))]
#[test]
fn avx2_row_kernels_refuse_slices_that_are_one_item_short() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    if !is_x86_feature_detected!("avx2") {
        eprintln!("NOTE: no AVX2 on this host; nothing to refuse");
        return;
    }
    let mut rng: Mulberry32 = Mulberry32::new(0xB0B0_0012);
    for (kind, format) in row_kernels() {
        for width in [32usize, 33, 64, 97] {
            let columns: usize = RowInput::new(&mut rng, kind, width).chroma[0].len();
            let bytes: usize = format.bytes_per_pixel() * width;
            // (which slice, how it is cut); luma defines the width of a row in
            // the kernels that take none, so those cannot see it cut.
            type Cut = fn(&mut RowInput);
            let mut cuts: Vec<(&str, Cut)> = Vec::new();
            if kind != RowKind::Gray {
                cuts.push(("Cb", |input| _ = input.chroma[0].pop()));
                cuts.push(("Cr", |input| _ = input.chroma[1].pop()));
            }
            if kind == RowKind::HalfH2V2 {
                cuts.push(("Cb of the other row", |input| _ = input.far[0].pop()));
                cuts.push(("Cr of the other row", |input| _ = input.far[1].pop()));
            }
            if matches!(kind, RowKind::HalfH2V2 | RowKind::HalfH2V1) {
                cuts.push(("scratch", |input| _ = input.sums.pop()));
            }
            let refused = |what: &str, input: &mut RowInput, len: usize| {
                let mut out: Vec<u8> = vec![0xA5; len];
                let mut kernel: RowKernel<'_> = input.kernel(kind, format);
                let result = catch_unwind(AssertUnwindSafe(|| kernel(&mut out)));
                assert!(
                    result.is_err(),
                    "{kind:?} to {format:?}, width {width}: accepted a short {what}"
                );
                assert!(
                    out.iter().all(|&b| b == 0xA5),
                    "{kind:?} to {format:?}, width {width}: wrote before refusing a short {what}"
                );
            };
            for (what, cut) in cuts {
                let mut input: RowInput = RowInput::new(&mut rng, kind, width);
                assert_eq!(input.chroma[0].len(), columns);
                cut(&mut input);
                refused(what, &mut input, bytes);
            }
            let mut input: RowInput = RowInput::new(&mut rng, kind, width);
            refused("output", &mut input, bytes - 1);
        }
    }
}

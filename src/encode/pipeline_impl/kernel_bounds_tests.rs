//! [`BlockDct::row`] against scalar code that is written out here, on planes
//! that end where their last block does.
//!
//! A vector kernel reads the blocks that lie inside the plane from it, and the
//! others from a copy whose edges repeat. Each plane is a heap allocation of
//! exactly `width * height` bytes, and so is each strip of it. Where a kernel
//! reads a block from the plane that is not whole, it panics (`block_lines`) or
//! takes a sample of the next line instead of the repeated edge. Where it reads
//! beyond the lines it was promised, AddressSanitizer reports it: the jobs
//! `asan` and `ubsan` of `.github/workflows/sanitizers.yml` run this module
//! (P4-191, #609).
//!
//! The reference shares nothing with `sampling.rs`, whose functions for whole
//! blocks are vector code themselves. It ends in the scalar transforms, which
//! `tests/regression_dct_method_parity.rs` compares with C.
//!
//! The workflow selects these tests by the module's name; keep it when moving
//! the file.

use super::block_dct::{BlockDct, Plane};
use super::DctMethod;
use crate::encode::tables::{quality_scale_quant_table, STD_LUMINANCE_QUANT_TABLE, ZIGZAG_ORDER};
use crate::simd::{detect_encoder_native, scalar, QuantDivisors};
use alloc::vec::Vec;

/// Columns and rows of a plane that make one sample of a block: the three that
/// have kernels and one that has none.
const RATIOS: [(usize, usize); 4] = [(1, 1), (2, 1), (2, 2), (4, 2)];

/// The transform with this build's kernels, and the scalar one.
fn transforms(method: DctMethod) -> (BlockDct, fn(&mut [i16; 64], &QuantDivisors, &mut [i16; 64])) {
    let quant: [u16; 64] = quality_scale_quant_table(&STD_LUMINANCE_QUANT_TABLE, 95);
    let scalar = match method {
        DctMethod::IsLow => scalar::scalar_fdct_quantize,
        DctMethod::IsFast => scalar::scalar_fdct_ifast_quantize,
        DctMethod::Float => scalar::scalar_fdct_float_quantize,
    };
    (
        BlockDct::new(&detect_encoder_native(), method, &quant),
        scalar,
    )
}

/// A block of `plane`, less 128, as `jcprepct.c` and `jcsample.c` make it.
///
/// Beyond the right edge the last column repeats. Below the plane the last
/// line completes its group of `v`, and then the last row of averages repeats.
fn reference_block(plane: Plane<'_>, (h, v): (usize, usize), left: usize, top: usize) -> [i16; 64] {
    let Plane { width, height, .. } = plane;
    core::array::from_fn(|index| {
        let (row, column): (usize, usize) = (index / 8, index % 8);
        let row: usize = (top / v + row).min((height - 1) / v);
        let mut sum: usize = 0;
        for y in row * v..(row + 1) * v {
            for x in left + column * h..left + (column + 1) * h {
                let y: usize = y.min(height - 1);
                sum += usize::from(plane.samples[y * width + x.min(width - 1)]);
            }
        }
        let rounding: usize = match (h, v) {
            (2, 1) => column % 2,
            (2, 2) => 1 + column % 2,
            _ => h * v / 2,
        };
        ((sum + rounding) / (h * v)) as i16 - 128
    })
}

/// Compares every block of `plane`: all blocks of a row in one call, and each
/// alone in a strip that ends with the block's last line.
fn compare(method: DctMethod, plane: Plane<'_>, (h, v): (usize, usize)) {
    let (dct, scalar) = transforms(method);
    let Plane { width, height, .. } = plane;
    let columns: usize = width.div_ceil(8 * h);

    for y in (0..height).step_by(8 * v) {
        let wanted: Vec<[i16; 64]> = (0..columns)
            .map(|column| {
                let mut output: [i16; 64] = [0; 64];
                let mut block: [i16; 64] = reference_block(plane, (h, v), column * 8 * h, y);
                scalar(&mut block, &dct.divisors, &mut output);
                output
            })
            .collect();

        let mut together: Vec<[i16; 64]> = vec![[i16::MIN; 64]; columns];
        dct.row(plane, (h, v), 0, y, &mut together);
        assert!(
            together == wanted,
            "{method:?}, {h}x{v}, the row at {y} of a {width}x{height} plane"
        );

        let end: usize = (y + 8 * v).min(height);
        let lines: Vec<u8> = plane.samples[y * width..end * width].to_vec();
        let strip = Plane {
            samples: &lines,
            width,
            height: end - y,
            top: y,
        };
        for (column, wanted) in wanted.iter().enumerate() {
            let mut alone: [[i16; 64]; 1] = [[i16::MIN; 64]];
            dct.row(strip, (h, v), column * 8 * h, y, &mut alone);
            assert!(
                alone[0] == *wanted,
                "{method:?}, {h}x{v}, the block at ({}, {y}) of a {width}x{height} plane",
                column * 8 * h
            );
        }
    }
}

/// Planes one to three blocks wide and one or two high that end with a block,
/// a line or a column before its end, or one behind it, and planes with any
/// part of one block. Neighbouring samples differ, so that one from the wrong place changes
/// the coefficients.
fn compare_at_the_edges(method: DctMethod) {
    let ends =
        |block: usize, blocks: usize| (1..=blocks).flat_map(move |n| block * n - 1..=block * n + 1);
    for (h, v) in RATIOS {
        let (columns, lines): (usize, usize) = (8 * h, 8 * v);
        let sizes = ends(columns, 3)
            .flat_map(|width| ends(lines, 2).map(move |height| (width, height)))
            .chain((1..columns).map(|width| (width, lines - 1)))
            .chain((1..lines).map(|height| (columns - 1, height)));
        for (width, height) in sizes {
            let mut samples: Vec<u8> = Vec::with_capacity(width * height);
            for y in 0..height {
                samples.extend((0..width).map(|x| ((x * 7 + y * 13) ^ (x * y)) as u8));
            }
            assert_eq!(samples.capacity(), samples.len(), "exact size");
            compare(method, Plane::whole(&samples, width, height), (h, v));
        }
    }
}

/// Blocks of black and white samples, their signs the product of a row's and
/// of a column's. Among these are the largest results that any step of either
/// pass can have.
fn compare_at_the_limits(method: DctMethod) {
    let is_white = |signs: usize, place: usize| signs >> (place % 8) & 1 == 1;
    let samples: Vec<u8> = (0..1024 * 1024)
        .map(|index| {
            let (y, x): (usize, usize) = (index / 1024, index % 1024);
            if is_white(y / 8, y) == is_white(x / 8, x) {
                255
            } else {
                0
            }
        })
        .collect();
    compare(method, Plane::whole(&samples, 1024, 1024), (1, 1));
}

/// The steps of the float transform round one after the other, and a kernel
/// has to round each as the scalar code does. With the steps of a real table
/// the last bit of a result almost never changes a coefficient. Here the
/// divisors bring the coefficients near 16,000, close to the 16,384 that the
/// quantizer's offset allows, and then a difference in the last bit of a few
/// thousand results shows.
fn compare_the_rounding_of_floats() {
    let (mut dct, scalar) = transforms(DctMethod::Float);
    let mut state: u32 = 1;
    for number in 0..400 {
        let samples: Vec<u8> = (0..64)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (state >> 16) as u8
            })
            .collect();
        let plane = Plane::whole(&samples, 8, 8);
        let block: [i16; 64] = reference_block(plane, (1, 1), 0, 0);
        let mut coefficients: [i16; 64] = [0; 64];
        dct.divisors.float_divisors = [1.0; 64];
        scalar(&mut block.clone(), &dct.divisors, &mut coefficients);
        for (coefficient, natural) in coefficients.iter().zip(ZIGZAG_ORDER) {
            let size: f32 = f32::from(coefficient.unsigned_abs());
            dct.divisors.float_divisors[natural] = 16_000.0 / (size + 1.0);
        }

        let mut wanted: [i16; 64] = [0; 64];
        scalar(&mut block.clone(), &dct.divisors, &mut wanted);
        let mut output: [[i16; 64]; 1] = [[0; 64]];
        dct.row(plane, (1, 1), 0, 0, &mut output);
        assert!(output[0] == wanted, "block {number}");
    }
}

/// The kernels exist where they should: without this, a comparison of scalar
/// code with itself would look like a success.
fn check_that_kernels_exist(method: DctMethod) {
    #[cfg(target_arch = "x86_64")]
    let are_expected: bool =
        crate::cpu_has!("avx2") && (method != DctMethod::Float || crate::cpu_has!("fma"));
    #[cfg(not(target_arch = "x86_64"))]
    let are_expected: bool = match method {
        DctMethod::IsLow => cfg!(any(target_arch = "aarch64", target_feature = "simd128")),
        DctMethod::IsFast => cfg!(target_arch = "aarch64"),
        DctMethod::Float => false,
    };
    if !are_expected {
        eprintln!("NOTE: no vector kernels for {method:?} here; scalar code is compared");
    }
    let rows = (detect_encoder_native().block_rows)(method);
    for kernel in [rows.h1v1, rows.h2v1, rows.h2v2] {
        assert_eq!(kernel.is_some(), are_expected, "{method:?}");
    }
}

#[test]
fn accurate_transform_of_rows_of_blocks_matches_scalar_code() {
    check_that_kernels_exist(DctMethod::IsLow);
    compare_at_the_edges(DctMethod::IsLow);
    compare_at_the_limits(DctMethod::IsLow);
}

#[test]
fn fast_transform_of_rows_of_blocks_matches_scalar_code() {
    check_that_kernels_exist(DctMethod::IsFast);
    compare_at_the_edges(DctMethod::IsFast);
    compare_at_the_limits(DctMethod::IsFast);
}

#[test]
fn float_transform_of_rows_of_blocks_matches_scalar_code() {
    check_that_kernels_exist(DctMethod::Float);
    compare_at_the_edges(DctMethod::Float);
    compare_at_the_limits(DctMethod::Float);
    compare_the_rounding_of_floats();
}

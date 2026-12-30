//! P4-358: `DctMethod::IsFast` against `djpeg -dct fast` where 16 bits are too
//! few.
//!
//! libjpeg-turbo computes the fast inverse DCT in 16 bits. The blocks of a
//! picture fit into them. Others wrap, and `jidctfst-sse2.asm` wraps elsewhere
//! than `jidctfst-neon.c`, so the reference is the `djpeg` of this architecture.
//! (An x86-64 test on an Arm Mac needs one from `LIBJPEG_TURBO_PREFIX`.)
//! `cross_check_dct_decode.rs` has ordinary pictures.

#![cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]

mod helpers;

use std::path::Path;

use libjpeg_turbo_rs::{
    compress, read_coefficients, write_coefficients, DctMethod, Decoder, JpegCoefficients,
    PixelFormat, ScalingFactor, Subsampling,
};

/// Blocks per side of the grayscale test image.
const BLOCKS: usize = 32;

/// Zigzag positions of the first row of a block, of its first column, and of the
/// coefficients in its first four rows and columns, for which the vector code has
/// a shorter way.
const ROW_0: [usize; 8] = [0, 1, 5, 6, 14, 15, 27, 28];
const COLUMN_0: [usize; 8] = [0, 2, 3, 9, 10, 20, 21, 35];
const CORNER: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 17, 18, 24];

struct Rng(u64);

impl Rng {
    fn below(&mut self, bound: u64) -> u64 {
        // SplitMix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z: u64 = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (z ^ (z >> 31)) % bound
    }

    /// A coefficient that the standard Huffman tables can code, of a random
    /// order of magnitude.
    fn coefficient(&mut self) -> i16 {
        let bound: u64 = 1 << (1 + self.below(10));
        self.below(2 * bound - 1) as i16 - (bound as i16 - 1)
    }
}

/// A grayscale image of random blocks whose quantizers are below `quant_end`.
fn random_blocks(rng: &mut Rng, quant_end: u64) -> JpegCoefficients {
    let side: usize = 8 * BLOCKS;
    let flat: Vec<u8> = vec![128u8; side * side];
    let jpeg: Vec<u8> = compress(
        &flat,
        side,
        side,
        PixelFormat::Grayscale,
        75,
        Subsampling::S444,
    )
    .expect("encode the carrier image");
    let mut image: JpegCoefficients = read_coefficients(&jpeg).expect("read the carrier image");
    for quantizer in image.quant_tables[0].iter_mut() {
        *quantizer = 1 + rng.below(quant_end - 1) as u16;
    }
    let everywhere: [usize; 64] = core::array::from_fn(|at| at);
    for (i, block) in image.components[0].blocks.iter_mut().enumerate() {
        *block = [0i16; 64];
        let places: &[usize] = match i % 7 {
            0 => &[0],
            1 => &ROW_0,
            2 => &COLUMN_0,
            3 | 4 => &CORNER,
            5 => &[],
            _ => &everywhere,
        };
        for &at in places {
            block[at] = rng.coefficient();
        }
        // One more coefficient anywhere, or a few alone.
        for _ in 0..[0, 0, 0, 0, 1, 4, 0][i % 7] {
            block[rng.below(64) as usize] = rng.coefficient();
        }
    }
    image
}

/// Asserts that this crate and `djpeg` decode `jpeg` to the same bytes.
fn assert_decodes_as_djpeg(djpeg: &Path, jpeg: &[u8], scale: (u32, u32), label: &str) {
    let input = helpers::TempFile::new(&format!("{label}.jpg"));
    let output = helpers::TempFile::new(&format!("{label}.pnm"));
    input.write_bytes(jpeg);
    let factor: String = format!("{}/{}", scale.0, scale.1);
    helpers::run_c_djpeg(
        djpeg,
        &["-dct", "fast", "-scale", &factor, "-pnm"],
        input.path(),
        output.path(),
    );

    let mut decoder = Decoder::new(jpeg).unwrap_or_else(|e| panic!("{label}: {e}"));
    decoder.set_dct_method(DctMethod::IsFast);
    decoder.set_scale(ScalingFactor::try_new(scale.0, scale.1).expect("supported scale"));
    let is_gray: bool = decoder.header().components.len() == 1;
    let ours = decoder
        .decode_image()
        .unwrap_or_else(|e| panic!("{label}: {e}"));

    let (width, height, theirs) = if is_gray {
        helpers::parse_pgm_file(output.path())
    } else {
        helpers::parse_ppm_file(output.path())
    };
    assert_eq!((ours.width, ours.height), (width, height), "{label}");
    assert_eq!(ours.data.len(), theirs.len(), "{label}");
    let different: usize = ours
        .data
        .iter()
        .zip(&theirs)
        .filter(|(ours, theirs)| ours != theirs)
        .count();
    if let Some(at) = ours.data.iter().zip(&theirs).position(|(a, b)| a != b) {
        let at_pixel: usize = at * width * height / theirs.len();
        panic!(
            "{label}: {different} of {} samples differ, the first at ({}, {}): {} for {} \
             (is `djpeg` built for {}?)",
            theirs.len(),
            at_pixel % width,
            at_pixel / width,
            ours.data[at],
            theirs[at],
            std::env::consts::ARCH
        );
    }
}

#[test]
fn oversized_blocks_match_djpeg_with_the_fast_method() {
    let djpeg: std::path::PathBuf = require_c_tool!("djpeg");
    let mut rng: Rng = Rng(0x358);
    // Ordinary tables, saturated 8-bit tables, and 16-bit tables, whose
    // products wrap in the dequantizer already.
    for (table, quant_end) in [("q16", 17u64), ("q255", 256), ("q65535", 65_536)] {
        for round in 0..4 {
            let image: JpegCoefficients = random_blocks(&mut rng, quant_end);
            let jpeg: Vec<u8> = write_coefficients(&image).expect("write the random blocks");
            assert_decodes_as_djpeg(&djpeg, &jpeg, (1, 1), &format!("fast_{table}_{round}"));
        }
    }
}

/// The picture that showed P4-358. At 1/2 its chroma has the 8x8 transform.
#[test]
fn synthetic_picture_matches_djpeg_with_the_fast_method() {
    let djpeg: std::path::PathBuf = require_c_tool!("djpeg");
    let jpeg: &[u8] =
        include_bytes!("fixtures/real_world/zune_synthetic_progressive_533x800.jpg").as_slice();
    for scale in [(1, 1), (1, 2)] {
        let label: String = format!("fast_synthetic_{}", scale.1);
        assert_decodes_as_djpeg(&djpeg, jpeg, scale, &label);
    }
}

/// `JSIMD_FORCENONE=1` takes the vector code away from both decoders. (Without
/// `std` this crate has no environment to read.)
#[cfg(feature = "std")]
#[test]
fn the_fast_method_without_vector_code_matches_djpeg() {
    const CHILD: &str = "LIBJPEG_P4_358_SCALAR_CHILD";
    if std::env::var_os(CHILD).is_some() {
        synthetic_picture_matches_djpeg_with_the_fast_method();
        oversized_blocks_match_djpeg_with_the_fast_method();
        return;
    }
    let status =
        std::process::Command::new(std::env::current_exe().expect("the path of this test"))
            .args([
                "--exact",
                "the_fast_method_without_vector_code_matches_djpeg",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("JSIMD_FORCENONE", "1")
            .status()
            .expect("run this test again");
    assert!(status.success(), "see the message above");
}

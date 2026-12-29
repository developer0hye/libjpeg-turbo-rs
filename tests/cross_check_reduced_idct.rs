//! P4-71: scaled decodes of blocks that no encoder produces.
//!
//! At 1/2 and 1/4 scale the decoder runs the 4x4 and 2x2 IDCTs. Inside the
//! range of 8-bit samples every implementation agrees. Outside it the scalar
//! kernels clamp in 32 bits while libjpeg-turbo's SIMD kernels wrap and
//! saturate in 16-bit lanes, so a corrupt file decodes differently. This suite
//! writes such blocks through the coefficient API and requires the pixels of
//! `djpeg`, which runs its SIMD kernels on these architectures.
//!
//! `src/simd/simd_parity_tests.rs` covers ordinary blocks against the scalar
//! kernels.

#![cfg(all(feature = "simd", any(target_arch = "aarch64", target_arch = "x86_64")))]

mod helpers;

use libjpeg_turbo_rs::{
    compress, read_coefficients, write_coefficients, Decoder, JpegCoefficients, PixelFormat,
    ScalingFactor, Subsampling,
};

/// Blocks per side of the grayscale test image.
const BLOCKS: usize = 32;

/// Zigzag positions of the coefficients in row 0 of a block. A block with no
/// others takes a shortcut of the 4x4 kernels that wraps where the full
/// transform saturates.
const ROW_0: [usize; 8] = [0, 1, 5, 6, 14, 15, 27, 28];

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
    for (i, block) in image.components[0].blocks.iter_mut().enumerate() {
        *block = [0i16; 64];
        match i % 4 {
            0 => block.iter_mut().for_each(|c| *c = rng.coefficient()),
            1 => ROW_0.iter().for_each(|&at| block[at] = rng.coefficient()),
            2 => block[0] = rng.coefficient(),
            _ => {
                for _ in 0..4 {
                    block[rng.below(64) as usize] = rng.coefficient();
                }
            }
        }
    }
    image
}

#[test]
fn oversized_blocks_match_djpeg_at_half_and_quarter_scale() {
    let djpeg: std::path::PathBuf = require_c_tool!("djpeg");
    let mut rng: Rng = Rng(0x71);
    // Ordinary tables, saturated 8-bit tables, and 16-bit tables, whose
    // products wrap in the dequantizer already.
    for (table, quant_end) in [("q16", 17u64), ("q255", 256), ("q65535", 65_536)] {
        for round in 0..4 {
            let image: JpegCoefficients = random_blocks(&mut rng, quant_end);
            let jpeg: Vec<u8> = write_coefficients(&image).expect("write the random blocks");
            for (denom, scale) in [(2u32, "1/2"), (4, "1/4")] {
                let label: String = format!("reduced_idct_{table}_{round}_{denom}");
                let input = helpers::TempFile::new(&format!("{label}.jpg"));
                let output = helpers::TempFile::new(&format!("{label}.pgm"));
                input.write_bytes(&jpeg);
                helpers::run_c_djpeg(
                    &djpeg,
                    &["-scale", scale, "-pnm"],
                    input.path(),
                    output.path(),
                );
                let (width, height, expected) = helpers::parse_pgm_file(output.path());

                let mut decoder = Decoder::new(&jpeg).expect("parse the random blocks");
                decoder.set_scale(ScalingFactor::try_new(1, denom).expect("supported scale"));
                decoder.set_output_format(PixelFormat::Grayscale);
                let decoded = decoder.decode_image().expect("decode the random blocks");
                assert_eq!((decoded.width, decoded.height), (width, height), "{label}");

                let size: usize = 8 / denom as usize;
                for (at, (ours, theirs)) in decoded.data.iter().zip(&expected).enumerate() {
                    let (x, y) = (at % width, at / width);
                    let block: usize = y / size * BLOCKS + x / size;
                    assert_eq!(
                        ours, theirs,
                        "{label}: sample ({x}, {y}) of block {block} {:?} with quantizers {:?}",
                        image.components[0].blocks[block], image.quant_tables[0]
                    );
                }
            }
        }
    }
}

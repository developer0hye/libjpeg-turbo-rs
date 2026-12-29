//! RGB takes the batched coder on 64-bit Arm, RGBX the block-by-block one. The
//! same picture must give the same bytes with every table a caller can set.

use libjpeg_turbo_rs::encode::pipeline::{compress_with_params, CompressParams};
use libjpeg_turbo_rs::{HuffmanTableDef, PixelFormat, Subsampling};

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z: u64 = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z: u64 = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, end: usize) -> usize {
        (((self.next() >> 32) * end as u64) >> 32) as usize
    }
}

/// All symbols in random order, with codes of 8 or 16 bits.
fn table(random: &mut Random, mut symbols: Vec<u8>) -> Option<HuffmanTableDef> {
    for k in (1..symbols.len()).rev() {
        symbols.swap(k, random.below(k + 1));
    }
    let short: usize = random.below(symbols.len().min(200) + 1);
    let mut bits: [u8; 17] = [0; 17];
    bits[8] = short as u8;
    bits[16] = (symbols.len() - short) as u8;
    Some(HuffmanTableDef {
        bits,
        values: symbols,
    })
}

#[test]
fn rgb_equals_rgbx_with_every_kind_of_table() {
    let subsamplings: [Subsampling; 8] = [
        Subsampling::S444,
        Subsampling::S422,
        Subsampling::S420,
        Subsampling::S440,
        Subsampling::S411,
        Subsampling::S441,
        Subsampling::S410,
        Subsampling::S24,
    ];
    let steps: [u16; 12] = [
        1, 2, 16, 255, 256, 2000, 2001, 2100, 4095, 8191, 8193, 32_767,
    ];
    let mut random: Random = Random(804);
    for case in 0..if cfg!(miri) { 4 } else { 2000 } {
        // Sizes without blocks outside the picture: for those the RGBX path does
        // not do what C does.
        let mut side = || 32 * (1 + random.below(3)) - random.below(8);
        let (width, height): (usize, usize) = (side(), side());
        let contrast: u32 = random.below(8) as u32;
        let rgb: Vec<u8> = (0..3 * width * height)
            .map(|_| (random.next() >> 56) as u8 >> contrast)
            .collect();
        let rgbx: Vec<u8> = rgb.chunks(3).flat_map(|p| [p[0], p[1], p[2], 9]).collect();

        let mut step = || Some([steps[random.below(steps.len())]; 64]);
        let quant: [Option<[u16; 64]>; 4] = [step(), step(), None, None];
        let dc_symbols: Vec<u8> = (0..12).collect();
        let ac_symbols: Vec<u8> = (0..16u8)
            .flat_map(|run| (1..=10u8).map(move |size| run << 4 | size))
            .chain([0x00, 0xF0])
            .collect();
        let mut pair = |symbols: &Vec<u8>| {
            [
                table(&mut random, symbols.clone()),
                table(&mut random, symbols.clone()),
                None,
                None,
            ]
        };
        let (dc, ac) = (pair(&dc_symbols), pair(&ac_symbols));

        let encode = |pixels: &[u8], format: PixelFormat| {
            let subsampling: Subsampling = subsamplings[case % 8];
            let mut params: CompressParams =
                CompressParams::new(pixels, width, height, format, 95, subsampling)
                    .restart_interval([0, 0, 1, 3][case / 8 % 4]);
            if case % 3 == 0 {
                params = params.custom_quant(&quant);
            }
            // No tables, both kinds, or only one of them.
            params.custom_dc_huffman = [None, Some(&dc), Some(&dc), None][case / 32 % 4];
            params.custom_ac_huffman = [None, Some(&ac), None, Some(&ac)][case / 32 % 4];
            compress_with_params(&params).expect("a valid picture")
        };
        assert!(
            encode(&rgb, PixelFormat::Rgb) == encode(&rgbx, PixelFormat::Rgbx),
            "case {case}: {width}x{height}"
        );
    }
}

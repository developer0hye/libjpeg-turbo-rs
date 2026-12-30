use libjpeg_turbo_rs::decode::idct;

#[test]
fn idct_dc_only_block() {
    let mut coeffs = [0i16; 64];
    coeffs[0] = 800;

    let output = idct::idct_8x8(&coeffs);

    let first = output[0];
    for &val in output.iter() {
        assert_eq!(val, first, "DC-only block should produce uniform output");
    }
    assert!(first > 0, "DC-only output should be positive");
}

#[test]
fn idct_all_zeros() {
    let coeffs = [0i16; 64];
    let output = idct::idct_8x8(&coeffs);

    for &val in output.iter() {
        assert_eq!(val, 0);
    }
}

#[test]
fn idct_known_values() {
    let mut coeffs = [0i16; 64];
    coeffs[0] = 512;
    coeffs[1] = 100;

    let output = idct::idct_8x8(&coeffs);

    // Vertically constant for this pattern: row 0 == row 1 of the
    // 8-wide block.
    const STRIDE: usize = 8;
    for col in 0..8 {
        assert_eq!(
            output[col],
            output[STRIDE + col],
            "rows should be identical for this coefficient pattern"
        );
    }
    // Horizontal variation expected
    assert_ne!(output[0], output[1]);
}

/// Pin the public outputs before clamping. Those of the float method are
/// v0.10.2's, which depend on the order of its operations. Those of the fast
/// method are what `jidctfst.c` computes in its 16-bit variables, as a model
/// written from that file says: up to v0.10.2 the inputs of three products were
/// wrapped too, which only damaged files show. The C pixel tests in
/// cross_check_dct_decode and cross_check_fast_idct also check both methods
/// after clipping.
#[test]
fn alternate_idcts_preserve_sparse_and_dense_block_outputs() {
    let mut state = 0x5cc9_23b1u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 16) as u16
    };
    let mut hashes = [0xcbf2_9ce4_8422_2325u64; 2];
    for case in 0..512 {
        let mut block = [0i16; 64];
        let mut quant = [0u16; 64];
        for i in 0..64 {
            let present = match case % 8 {
                0 => i == 0,
                1 => i < 8,
                2 => i % 8 == 0,
                3 => i == case / 8,
                4 => i / 8 < 4 && i % 8 < 4,
                5 => next() & 7 == 0,
                _ => true,
            };
            if present {
                block[i] = (next() as i16) >> (case / 8 % 6);
            }
            quant[i] = 1 + next() % 255;
        }
        let float = idct::idct_float_8x8(&block, &quant);
        if case % 3 == 0 {
            quant.fill_with(&mut next);
        }
        let fast = idct::idct_ifast_8x8(&block, &quant);
        for (hash, samples) in hashes.iter_mut().zip([fast, float]) {
            for byte in samples.into_iter().flat_map(i16::to_le_bytes) {
                *hash = (*hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
    }
    assert_eq!(hashes, [0x68c5_f99c_ac24_7fed, 0x8bc5_559a_d1f9_9b65]);
}

/// Subtract the output bias in the same wrapping domain as a release
/// conversion when the float-to-i32 cast saturates at i32::MIN.
#[test]
fn float_idct_preserves_bias_at_the_lower_conversion_limit() {
    let block = [i16::MIN; 64];
    let quant = [u16::MAX; 64];
    let samples = idct::idct_float_8x8(&block, &quant);
    assert_eq!(samples[0], -128);
}

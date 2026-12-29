mod helpers;

use libjpeg_turbo_rs::{compress_arithmetic, decompress_to, PixelFormat, Subsampling};

fn make_gradient(w: usize, h: usize) -> Vec<u8> {
    let mut pixels: Vec<u8> = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let i: usize = (y * w + x) * 3;
            pixels[i] = (x * 4) as u8;
            pixels[i + 1] = (y * 5) as u8;
            pixels[i + 2] = ((x + y) * 2) as u8;
        }
    }
    pixels
}

/// Arithmetic roundtrip: verify decoded pixels are close to input (JPEG is lossy).
fn assert_arithmetic_roundtrip(
    pixels: &[u8],
    w: usize,
    h: usize,
    pf: PixelFormat,
    quality: u8,
    ss: Subsampling,
    max_allowed_diff: u8,
) {
    let jpeg: Vec<u8> = compress_arithmetic(pixels, w, h, pf, quality, ss).unwrap();
    let img = decompress_to(&jpeg, pf).unwrap();
    assert_eq!(img.width, w);
    assert_eq!(img.height, h);
    assert_eq!(img.data.len(), pixels.len());
    let max_diff: u8 = pixels
        .iter()
        .zip(img.data.iter())
        .map(|(&a, &b)| (a as i16 - b as i16).unsigned_abs() as u8)
        .max()
        .unwrap_or(0);
    assert!(
        max_diff <= max_allowed_diff,
        "arithmetic {:?} Q{} {:?} {}x{}: max_diff={} (expected <= {})",
        pf,
        quality,
        ss,
        w,
        h,
        max_diff,
        max_allowed_diff
    );
}

#[test]
fn arithmetic_roundtrip_grayscale() {
    let pixels: Vec<u8> = vec![128u8; 8 * 8];
    assert_arithmetic_roundtrip(
        &pixels,
        8,
        8,
        PixelFormat::Grayscale,
        75,
        Subsampling::S444,
        5,
    );
}

#[test]
fn arithmetic_roundtrip_rgb_444() {
    let pixels: Vec<u8> = vec![128u8; 32 * 32 * 3];
    assert_arithmetic_roundtrip(&pixels, 32, 32, PixelFormat::Rgb, 75, Subsampling::S444, 5);
}

#[test]
fn arithmetic_roundtrip_rgb_420() {
    let pixels: Vec<u8> = vec![128u8; 32 * 32 * 3];
    assert_arithmetic_roundtrip(&pixels, 32, 32, PixelFormat::Rgb, 75, Subsampling::S420, 10);
}

#[test]
fn arithmetic_roundtrip_rgb_420_gradient() {
    let (w, h): (usize, usize) = (64, 48);
    let pixels: Vec<u8> = make_gradient(w, h);
    assert_arithmetic_roundtrip(&pixels, w, h, PixelFormat::Rgb, 90, Subsampling::S420, 20);
}

#[test]
fn arithmetic_roundtrip_rgb_422() {
    let pixels: Vec<u8> = vec![128u8; 32 * 32 * 3];
    assert_arithmetic_roundtrip(&pixels, 32, 32, PixelFormat::Rgb, 75, Subsampling::S422, 10);
}

/// C djpeg cross-validation: Rust arithmetic encode → C djpeg decode must
/// match Rust decode. Target: diff=0.
#[test]
fn arithmetic_c_djpeg_cross_validation_diff_zero() {
    let djpeg = require_c_tool!("djpeg");

    let (w, h): (usize, usize) = (32, 32);
    let pixels: Vec<u8> = make_gradient(w, h);

    for &ss in &[Subsampling::S444, Subsampling::S422, Subsampling::S420] {
        let jpeg: Vec<u8> = compress_arithmetic(&pixels, w, h, PixelFormat::Rgb, 90, ss).unwrap();
        let rust_dec = decompress_to(&jpeg, PixelFormat::Rgb).unwrap();

        let (width, height, c_pixels) =
            helpers::decode_with_c_djpeg(&djpeg, &jpeg, &format!("arithmetic_{ss:?}"));
        assert_eq!((width, height), (w, h));
        assert_eq!(rust_dec.data, c_pixels, "arithmetic {ss:?}");
    }
}

#[test]
fn arithmetic_produces_valid_markers() {
    let pixels = vec![128u8; 8 * 8 * 3];
    let jpeg = compress_arithmetic(&pixels, 8, 8, PixelFormat::Rgb, 75, Subsampling::S444).unwrap();
    // SOI marker
    assert_eq!(jpeg[0], 0xFF);
    assert_eq!(jpeg[1], 0xD8);
    // EOI marker
    assert_eq!(jpeg[jpeg.len() - 2], 0xFF);
    assert_eq!(jpeg[jpeg.len() - 1], 0xD9);
    // Should contain SOF9 marker (0xFFC9) somewhere
    let has_sof9 = jpeg.windows(2).any(|w| w[0] == 0xFF && w[1] == 0xC9);
    assert!(
        has_sof9,
        "JPEG should contain SOF9 marker for arithmetic coding"
    );
}

/// Exercise the decision loop across carry, stuffing, refinement and restart
/// boundaries. Compare the two writers directly and both readers on each JPEG.
#[test]
fn arithmetic_decisions_match_c_across_restart_boundaries() {
    use libjpeg_turbo_rs::Encoder;
    let cjpeg = require_c_tool!("cjpeg");
    let djpeg = require_c_tool!("djpeg");
    let (w, h) = (67usize, 53usize);
    let mut state = 0xAEB6CB53u32;
    let pixels: Vec<_> = (0..w * h * 3)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as u8
        })
        .collect();
    let ppm = helpers::build_ppm(&pixels, w, h);
    for (sampling, factors) in [
        (Subsampling::S420, "2x2,1x1,1x1"),
        (Subsampling::S444, "1x1,1x1,1x1"),
    ] {
        for progressive in [false, true] {
            for restart in [0, 1, 7] {
                let label = format!("arith_{sampling:?}_{progressive}_{restart}");
                let rust = Encoder::new(&pixels, w, h, PixelFormat::Rgb)
                    .quality(91)
                    .subsampling(sampling)
                    .arithmetic(true)
                    .progressive(progressive)
                    .restart_blocks(restart)
                    .encode()
                    .unwrap();
                let interval = format!("{restart}B");
                let mut args = vec![
                    "-quality",
                    "91",
                    "-arithmetic",
                    "-sample",
                    factors,
                    "-restart",
                    &interval,
                ];
                if progressive {
                    args.push("-progressive");
                }
                let stock = helpers::encode_with_c_cjpeg(&cjpeg, &ppm, &args, &label);
                let (cw, ch, expected) = helpers::decode_with_c_djpeg(&djpeg, &stock, &label);
                assert_eq!((cw, ch), (w, h));
                let decoder = libjpeg_turbo_rs::Decoder::new(&stock).unwrap();
                assert!(decoder.is_arithmetic(), "{label}");
                assert_eq!(decoder.header().is_progressive, progressive, "{label}");
                let decoded = decoder
                    .with_output_format(PixelFormat::Rgb)
                    .decode_image()
                    .unwrap();
                let mismatch = decoded.data.iter().zip(&expected).position(|(a, b)| a != b);
                assert_eq!(decoded.data.len(), expected.len(), "{label}");
                assert_eq!(mismatch, None, "{label} pixels");
                assert_eq!(
                    rust.iter().zip(&stock).position(|(a, b)| a != b),
                    None,
                    "{label} byte"
                );
                assert_eq!(rust.len(), stock.len(), "{label} length");
            }
        }
    }
}

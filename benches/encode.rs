use criterion::{criterion_group, criterion_main, Criterion};
use libjpeg_turbo_rs::simd::{self, QuantDivisors};
use std::hint::black_box;

fn bench_fdct_quantize_8x8(c: &mut Criterion) {
    let enc = simd::detect_encoder();

    let mut input = [0i16; 64];
    for i in 0..64 {
        input[i] = (i as i16 * 3) - 96;
    }
    use libjpeg_turbo_rs::encode::pipeline::compute_reciprocal;
    let divisors = [128u16; 64]; // pre-scaled (16 * 8)
    let mut reciprocals = [0u16; 64];
    let mut corrections = [0u16; 64];
    let mut shifts = [0i16; 64];
    let mut scales = [0u16; 64];
    for i in 0..64 {
        let (r, c, sc, s) = compute_reciprocal(divisors[i]);
        reciprocals[i] = r;
        corrections[i] = c;
        scales[i] = sc;
        shifts[i] = s;
    }
    let mut divisors_zigzag = [0u16; 64];
    let mut reciprocals_zigzag = [0u16; 64];
    let mut corrections_zigzag = [0u16; 64];
    let mut shifts_zigzag = [0i16; 64];
    let mut scales_zigzag = [0u16; 64];
    divisors_zigzag.copy_from_slice(&divisors);
    reciprocals_zigzag.copy_from_slice(&reciprocals);
    corrections_zigzag.copy_from_slice(&corrections);
    shifts_zigzag.copy_from_slice(&shifts);
    scales_zigzag.copy_from_slice(&scales);
    // Float divisors mirror `1 / (quant * 8)` — irrelevant for the
    // integer `fdct_quantize` benchmarked here, but the struct is
    // shared with the float-FDCT path so all fields must be filled.
    let float_divisors = [1.0f32 / 128.0f32; 64];
    let float_divisors_zigzag = float_divisors;
    let quant = QuantDivisors {
        divisors,
        reciprocals,
        corrections,
        shifts,
        scales,
        divisors_zigzag,
        reciprocals_zigzag,
        corrections_zigzag,
        shifts_zigzag,
        scales_zigzag,
        float_divisors,
        float_divisors_zigzag,
    };
    let mut output = [0i16; 64];

    c.bench_function("fdct_quantize_8x8", |b| {
        b.iter(|| {
            (enc.fdct_quantize)(black_box(&mut input), black_box(&quant), &mut output);
            black_box(&output);
        })
    });
}

fn bench_rgb_to_ycbcr_row(c: &mut Criterion) {
    let enc = simd::detect_encoder();

    for width in [320, 640, 1920] {
        let rgb: Vec<u8> = (0..width * 3).map(|i| (i % 256) as u8).collect();
        let mut y = vec![0u8; width];
        let mut cb = vec![0u8; width];
        let mut cr = vec![0u8; width];

        c.bench_function(&format!("rgb_to_ycbcr_row_{width}"), |b| {
            b.iter(|| {
                // Validating wrapper — see the note in `benches/decode.rs`.
                enc.rgb_to_ycbcr_row(black_box(&rgb), &mut y, &mut cb, &mut cr, width);
                black_box((&y, &cb, &cr));
            })
        });
    }
}

fn bench_full_encode(c: &mut Criterion) {
    use libjpeg_turbo_rs::{PixelFormat, Subsampling};

    struct EncodeCase {
        name: &'static str,
        fixture: &'static str,
        subsampling: Subsampling,
    }

    let cases = [
        EncodeCase {
            name: "encode_320x240_420",
            fixture: "tests/fixtures/photo_320x240_420.jpg",
            subsampling: Subsampling::S420,
        },
        EncodeCase {
            name: "encode_320x240_422",
            fixture: "tests/fixtures/photo_320x240_422.jpg",
            subsampling: Subsampling::S422,
        },
        EncodeCase {
            name: "encode_320x240_444",
            fixture: "tests/fixtures/photo_320x240_444.jpg",
            subsampling: Subsampling::S444,
        },
        EncodeCase {
            name: "encode_640x480_422",
            fixture: "tests/fixtures/photo_640x480_422.jpg",
            subsampling: Subsampling::S422,
        },
        EncodeCase {
            name: "encode_640x480_444",
            fixture: "tests/fixtures/photo_640x480_444.jpg",
            subsampling: Subsampling::S444,
        },
        EncodeCase {
            name: "encode_1920x1080_420",
            fixture: "tests/fixtures/photo_1920x1080_420.jpg",
            subsampling: Subsampling::S420,
        },
        EncodeCase {
            name: "encode_1920x1080_422",
            fixture: "tests/fixtures/photo_1920x1080_422.jpg",
            subsampling: Subsampling::S422,
        },
        EncodeCase {
            name: "encode_1920x1080_444",
            fixture: "tests/fixtures/photo_1920x1080_444.jpg",
            subsampling: Subsampling::S444,
        },
    ];

    for case in &cases {
        let jpeg_data = match std::fs::read(case.fixture) {
            Ok(d) => d,
            Err(_) => continue,
        };
        let image = libjpeg_turbo_rs::decompress(&jpeg_data).unwrap();

        c.bench_function(case.name, |b| {
            b.iter(|| {
                let result = libjpeg_turbo_rs::compress(
                    black_box(&image.data),
                    image.width,
                    image.height,
                    PixelFormat::Rgb,
                    75,
                    case.subsampling,
                )
                .unwrap();
                black_box(&result);
            })
        });
    }
}

// Non-fused paths used to repack Cb and Cr for each MCU. Use the same
// full-color fixture for all sampling factors and DCT methods.
fn bench_baseline_chroma(c: &mut Criterion) {
    use libjpeg_turbo_rs::{decompress, DctMethod, Encoder, PixelFormat, Subsampling};

    let jpeg = std::fs::read("tests/fixtures/photo_1920x1080_420.jpg").expect("benchmark fixture");
    let rgb = decompress(&jpeg).expect("decode benchmark fixture");
    for (sampling, method) in [
        (Subsampling::S420, DctMethod::IsFast),
        (Subsampling::S420, DctMethod::Float),
        (Subsampling::S440, DctMethod::IsLow),
        (Subsampling::S411, DctMethod::IsLow),
        (Subsampling::S441, DctMethod::IsLow),
        (Subsampling::S410, DctMethod::IsLow),
        (Subsampling::S24, DctMethod::IsLow),
    ] {
        let encoder = Encoder::new(&rgb.data, rgb.width, rgb.height, PixelFormat::Rgb)
            .quality(if method == DctMethod::IsLow { 75 } else { 85 })
            .subsampling(sampling)
            .dct_method(method);
        c.bench_function(
            &format!("baseline_chroma/1920x1080_{sampling:?}_{method:?}"),
            |b| b.iter(|| black_box(encoder.encode().expect("encode color"))),
        );
    }
}

fn bench_gathered_chroma(c: &mut Criterion) {
    use libjpeg_turbo_rs::{decompress, DctMethod, Encoder, PixelFormat, Subsampling};

    let jpeg = std::fs::read("tests/fixtures/photo_1920x1080_420.jpg").expect("benchmark fixture");
    let rgb = decompress(&jpeg).expect("decode benchmark fixture");
    for (sampling, method, arithmetic) in [
        (Subsampling::S420, DctMethod::IsLow, false),
        (Subsampling::S420, DctMethod::IsFast, false),
        (Subsampling::S420, DctMethod::Float, false),
        (Subsampling::S440, DctMethod::IsLow, false),
        (Subsampling::S411, DctMethod::IsLow, false),
        (Subsampling::S440, DctMethod::IsLow, true),
        (Subsampling::S411, DctMethod::IsLow, true),
    ] {
        let encoder = Encoder::new(&rgb.data, rgb.width, rgb.height, PixelFormat::Rgb)
            .quality(85)
            .subsampling(sampling)
            .dct_method(method)
            .optimize_huffman(!arithmetic)
            .arithmetic(arithmetic);
        let mode = if arithmetic {
            "arithmetic"
        } else {
            "optimized"
        };
        c.bench_function(&format!("chroma/{mode}/{sampling:?}_{method:?}"), |b| {
            b.iter(|| black_box(encoder.encode().expect("encode color")))
        });
    }
}

fn bench_baseline_grayscale(c: &mut Criterion) {
    use libjpeg_turbo_rs::{decompress_to, Encoder, PixelFormat};

    for fixture in ["photo_3840x2160_420", "graphic_1920x1080_420"] {
        let jpeg =
            std::fs::read(format!("tests/fixtures/{fixture}.jpg")).expect("benchmark fixture");
        let gray = decompress_to(&jpeg, PixelFormat::Grayscale).expect("decode benchmark fixture");
        let encoder =
            Encoder::new(&gray.data, gray.width, gray.height, PixelFormat::Grayscale).quality(85);
        c.bench_function(&format!("baseline_grayscale/{fixture}"), |b| {
            b.iter(|| black_box(encoder.encode().expect("encode grayscale")))
        });
    }
}

criterion_group!(
    benches,
    bench_fdct_quantize_8x8,
    bench_rgb_to_ycbcr_row,
    bench_full_encode,
    bench_baseline_chroma,
    bench_gathered_chroma,
    bench_baseline_grayscale,
);
criterion_main!(benches);

use criterion::{criterion_group, criterion_main, Bencher, Criterion};
use libjpeg_turbo_rs::api::streaming::StreamingDecoder;
use libjpeg_turbo_rs::{compress, simd, PixelFormat, ScalingFactor, Subsampling};
use std::hint::black_box;

fn bench_idct_8x8(c: &mut Criterion) {
    let routines = simd::detect();

    // Typical JPEG block: DC + some AC coefficients (zigzag order)
    let mut coeffs = [0i16; 64];
    coeffs[0] = 1024;
    coeffs[1] = -50;
    coeffs[2] = 30;
    coeffs[3] = -10;
    coeffs[4] = 5;
    coeffs[5] = -3;

    let quant = [16u16; 64];
    let mut output = [0u8; 64];

    c.bench_function("idct_8x8", |b| {
        b.iter(|| {
            (routines.idct_islow)(black_box(&coeffs), black_box(&quant), &mut output);
            black_box(&output);
        })
    });
}

fn bench_ycbcr_to_rgb_row(c: &mut Criterion) {
    let routines = simd::detect();
    let width = 640;
    let y: Vec<u8> = (0..width).map(|i| (i % 256) as u8).collect();
    let cb: Vec<u8> = (0..width).map(|i| ((i + 64) % 256) as u8).collect();
    let cr: Vec<u8> = (0..width).map(|i| ((i + 128) % 256) as u8).collect();
    let mut rgb = vec![0u8; width * 3];

    c.bench_function("ycbcr_to_rgb_row_640", |b| {
        b.iter(|| {
            // The validating wrapper, not the raw pointer: it is the only
            // externally callable path (P4-135, #474), so it is what a
            // downstream caller's timing actually reflects. The four length
            // comparisons it adds are constant against a 640-pixel row.
            routines.ycbcr_to_rgb_row(
                black_box(&y),
                black_box(&cb),
                black_box(&cr),
                &mut rgb,
                width,
            );
            black_box(&rgb);
        })
    });
}

fn bench_fancy_upsample_h2v1(c: &mut Criterion) {
    let routines = simd::detect();
    let in_width = 320;
    let input: Vec<u8> = (0..in_width).map(|i| (i % 256) as u8).collect();
    let mut output = vec![0u8; in_width * 2];

    c.bench_function("fancy_h2v1_320", |b| {
        b.iter(|| {
            routines.fancy_upsample_h2v1(black_box(&input), in_width, &mut output);
            black_box(&output);
        })
    });
}

// --- Full decode benchmarks: various resolutions, subsampling, content ---

struct BenchCase {
    name: &'static str,
    path: &'static str,
}

const BENCH_CASES: &[BenchCase] = &[
    // Resolution scaling (all 4:2:0, photo-like content)
    BenchCase {
        name: "photo_64x64_420",
        path: "tests/fixtures/photo_64x64_420.jpg",
    },
    BenchCase {
        name: "photo_320x240_420",
        path: "tests/fixtures/photo_320x240_420.jpg",
    },
    BenchCase {
        name: "decode_640x480",
        path: "tests/fixtures/gradient_640x480.jpg",
    },
    BenchCase {
        name: "photo_1280x720_420",
        path: "tests/fixtures/photo_1280x720_420.jpg",
    },
    BenchCase {
        name: "photo_1920x1080_420",
        path: "tests/fixtures/photo_1920x1080_420.jpg",
    },
    BenchCase {
        name: "photo_2560x1440_420",
        path: "tests/fixtures/photo_2560x1440_420.jpg",
    },
    BenchCase {
        name: "photo_3840x2160_420",
        path: "tests/fixtures/photo_3840x2160_420.jpg",
    },
    // Subsampling modes
    BenchCase {
        name: "photo_320x240_444",
        path: "tests/fixtures/photo_320x240_444.jpg",
    },
    BenchCase {
        name: "photo_320x240_422",
        path: "tests/fixtures/photo_320x240_422.jpg",
    },
    BenchCase {
        name: "photo_640x480_444",
        path: "tests/fixtures/photo_640x480_444.jpg",
    },
    BenchCase {
        name: "photo_640x480_422",
        path: "tests/fixtures/photo_640x480_422.jpg",
    },
    BenchCase {
        name: "photo_1920x1080_444",
        path: "tests/fixtures/photo_1920x1080_444.jpg",
    },
    BenchCase {
        name: "photo_1920x1080_422",
        path: "tests/fixtures/photo_1920x1080_422.jpg",
    },
    // Content types (640x480)
    BenchCase {
        name: "graphic_640x480_420",
        path: "tests/fixtures/graphic_640x480_420.jpg",
    },
    BenchCase {
        name: "checker_640x480_420",
        path: "tests/fixtures/checker_640x480_420.jpg",
    },
    // Large graphic
    BenchCase {
        name: "graphic_1920x1080_420",
        path: "tests/fixtures/graphic_1920x1080_420.jpg",
    },
    // Restart markers
    BenchCase {
        name: "photo_640x480_420_rst",
        path: "tests/fixtures/photo_640x480_420_rst.jpg",
    },
    // Progressive (multi-scan)
    BenchCase {
        name: "prog_photo_640x480_444",
        path: "tests/fixtures/photo_640x480_444_prog.jpg",
    },
    BenchCase {
        name: "prog_photo_640x480_422",
        path: "tests/fixtures/photo_640x480_422_prog.jpg",
    },
    BenchCase {
        name: "prog_photo_1920x1080_420",
        path: "tests/fixtures/photo_1920x1080_420_prog.jpg",
    },
    BenchCase {
        name: "prog_photo_1920x1080_444",
        path: "tests/fixtures/photo_1920x1080_444_prog.jpg",
    },
    BenchCase {
        name: "prog_photo_3840x2160_420",
        path: "tests/fixtures/photo_3840x2160_420_prog.jpg",
    },
];

fn bench_full_decode_matrix(c: &mut Criterion) {
    for case in BENCH_CASES {
        let jpeg_data = std::fs::read(case.path)
            .unwrap_or_else(|_| panic!("{} fixture required for benchmarks", case.path));

        c.bench_function(case.name, |b| {
            b.iter(|| {
                let image = libjpeg_turbo_rs::decompress(black_box(&jpeg_data)).unwrap();
                black_box(&image.data);
            })
        });
    }
}

fn measure_scaled_rgb(b: &mut Bencher<'_>, data: &[u8], scale: ScalingFactor) {
    b.iter(|| {
        let mut decoder = StreamingDecoder::new(black_box(data)).expect("header");
        decoder.set_output_format(PixelFormat::Rgb);
        if scale.num() != scale.denom() {
            decoder.set_scale(scale);
        }
        black_box(decoder.decode().expect("scaled RGB"))
    });
}

// Issue #793: a large, smooth baseline source makes the fixed cost per
// encoded block visible even when the thumbnail has only 750 x 500 pixels.
fn bench_scaled_rgb(c: &mut Criterion) {
    // Generate once, outside the timer, and only for matching benchmarks.
    let jpeg = std::cell::LazyCell::new(|| {
        let (width, height) = (6000, 4000);
        let mut rgb = Vec::with_capacity(width * height * 3);
        for y in 0..height {
            for x in 0..width {
                rgb.extend_from_slice(&[
                    (x * 255 / (width - 1)) as u8,
                    (y * 255 / (height - 1)) as u8,
                    ((x + y) * 255 / (width + height - 2)) as u8,
                ]);
            }
        }
        compress(&rgb, width, height, PixelFormat::Rgb, 90, Subsampling::S420)
            .expect("encode 24 MP baseline gradient")
    });
    let mut group = c.benchmark_group("scaled_rgb_6000x4000_420");
    group
        .sample_size(10)
        .sampling_mode(criterion::SamplingMode::Flat);
    for scale in ScalingFactor::SUPPORTED
        .iter()
        .rev()
        .filter(|s| s.num() <= s.denom())
    {
        let name = format!("{}_{}", scale.num(), scale.denom());
        group.bench_function(name, |b| measure_scaled_rgb(b, &jpeg, *scale));
    }
    group.finish();

    // The detailed photo skips the lookup table. Its thumbnail measures
    // the cost of keeping the general Huffman path available (#793).
    let detail = std::cell::LazyCell::new(|| {
        std::fs::read("tests/fixtures/photo_3840x2160_420.jpg").expect("4K photo")
    });
    let mut photo = c.benchmark_group("scaled_rgb_photo_3840x2160_420");
    photo
        .sample_size(10)
        .sampling_mode(criterion::SamplingMode::Flat);
    photo.bench_function("1_8", |b| {
        measure_scaled_rgb(b, &detail, ScalingFactor::try_new(1, 8).unwrap());
    });
    photo.finish();
}

fn bench_decoder_new(c: &mut Criterion) {
    let jpeg_data = std::fs::read("tests/fixtures/gradient_640x480.jpg")
        .expect("gradient_640x480.jpg fixture required for benchmarks");

    c.bench_function("decoder_new_640x480", |b| {
        b.iter(|| {
            let decoder = StreamingDecoder::new(black_box(&jpeg_data)).unwrap();
            black_box(decoder.header());
        })
    });
}

fn bench_full_decode_reuse_header(c: &mut Criterion) {
    let jpeg_data = std::fs::read("tests/fixtures/gradient_640x480.jpg")
        .expect("gradient_640x480.jpg fixture required for benchmarks");
    let decoder = StreamingDecoder::new(&jpeg_data).expect("streaming decoder fixture");

    c.bench_function("decode_640x480_reuse_header", |b| {
        b.iter(|| {
            let image = decoder.decode().unwrap();
            black_box(&image.data);
        })
    });
}

criterion_group!(
    benches,
    bench_idct_8x8,
    bench_ycbcr_to_rgb_row,
    bench_fancy_upsample_h2v1,
    bench_decoder_new,
    bench_full_decode_matrix,
    bench_scaled_rgb,
    bench_full_decode_reuse_header,
);
criterion_main!(benches);

use criterion::{criterion_group, criterion_main, Criterion};
use libjpeg_turbo_rs::{decompress_to, yuv, PixelFormat, Subsampling};
use std::hint::black_box;

fn standalone_conversion(c: &mut Criterion) {
    let jpeg = std::fs::read("tests/fixtures/photo_1920x1080_420.jpg").expect("benchmark fixture");
    for (format, sampling) in [
        (PixelFormat::Rgb, Subsampling::S420),
        (PixelFormat::Rgb, Subsampling::S444),
        (PixelFormat::Rgb, Subsampling::S411),
        (PixelFormat::Rgba, Subsampling::S420),
        (PixelFormat::Bgr, Subsampling::S422),
        (PixelFormat::Argb, Subsampling::S420),
    ] {
        let image = decompress_to(&jpeg, format).expect("decode benchmark fixture");
        let (width, height) = (image.width, image.height);
        let label = format!("{format:?}_{sampling:?}");
        let packed = yuv::encode_yuv(&image.data, width, height, format, sampling).unwrap();
        c.bench_function(&format!("to_yuv/{label}"), |b| {
            b.iter(|| {
                yuv::encode_yuv(black_box(&image.data), width, height, format, sampling).unwrap()
            })
        });
        c.bench_function(&format!("from_yuv/{label}"), |b| {
            b.iter(|| yuv::decode_yuv(black_box(&packed), width, height, sampling, format).unwrap())
        });
    }
}

criterion_group!(benches, standalone_conversion);
criterion_main!(benches);

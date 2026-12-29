//! Lossless throughput on the same RGB photo at two sample widths.
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use libjpeg_turbo_rs::encode::pipeline::compress_lossless_extended;
use libjpeg_turbo_rs::{compress_16bit, decompress, decompress_16bit, PixelFormat};
use std::hint::black_box;

fn lossless(c: &mut Criterion) {
    for size in ["640x480", "1920x1080"] {
        let path = format!("tests/fixtures/photo_{size}_420.jpg");
        let image = decompress(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(image.pixel_format, PixelFormat::Rgb);
        let (w, h) = (image.width, image.height);
        let rgb = image.data;
        let wide: Vec<u16> = rgb.iter().map(|&v| u16::from(v) * 257).collect();
        let mut group = c.benchmark_group(format!("lossless/{size}"));
        group.sample_size(10);
        group.throughput(Throughput::Elements((w * h) as u64));
        for predictor in [1, 5] {
            let jpeg =
                compress_lossless_extended(&rgb, w, h, PixelFormat::Rgb, predictor, 0, 0).unwrap();
            let jpeg16 = compress_16bit(&wide, w, h, 3, predictor, 0).unwrap();
            assert_eq!(decompress(&jpeg).unwrap().data, rgb);
            assert_eq!(decompress_16bit(&jpeg16).unwrap().data, wide);
            group.bench_function(format!("encode8/p{predictor}"), |b| {
                b.iter(|| {
                    compress_lossless_extended(
                        black_box(&rgb),
                        w,
                        h,
                        PixelFormat::Rgb,
                        predictor,
                        0,
                        0,
                    )
                    .unwrap()
                })
            });
            group.bench_function(format!("encode16/p{predictor}"), |b| {
                b.iter(|| compress_16bit(black_box(&wide), w, h, 3, predictor, 0).unwrap())
            });
            group.bench_function(format!("decode8/p{predictor}"), |b| {
                b.iter(|| decompress(black_box(&jpeg)).unwrap())
            });
            group.bench_function(format!("decode16/p{predictor}"), |b| {
                b.iter(|| decompress_16bit(black_box(&jpeg16)).unwrap())
            });
        }
        group.finish();
    }
}

criterion_group!(benches, lossless);
criterion_main!(benches);

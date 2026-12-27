//! Wide-sample DCT throughput with and without chroma subsampling.
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use libjpeg_turbo_rs::{compress_12bit, decompress, decompress_12bit, PixelFormat, Subsampling};
use std::hint::black_box;

fn precision(c: &mut Criterion) {
    for size in ["640x480", "1920x1080"] {
        let path = format!("tests/fixtures/photo_{size}_420.jpg");
        let image = decompress(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(image.pixel_format, PixelFormat::Rgb);
        let (width, height) = (image.width, image.height);
        // Exercise the low bits too, with a repeatable pattern.
        let wide: Vec<i16> = image
            .data
            .iter()
            .enumerate()
            .map(|(i, &v)| i16::from(v) * 16 + ((i * 17 + i / 19) % 16) as i16)
            .collect();
        let mut group = c.benchmark_group(format!("precision12/{size}"));
        group.sample_size(10);
        group.throughput(Throughput::Elements((width * height) as u64));
        for sampling in [Subsampling::S420, Subsampling::S444] {
            let jpeg = compress_12bit(&wide, width, height, 3, 85, sampling).unwrap();
            assert_eq!(decompress_12bit(&jpeg).unwrap().data.len(), wide.len());
            group.bench_function(format!("encode/{sampling:?}"), |b| {
                b.iter(|| compress_12bit(black_box(&wide), width, height, 3, 85, sampling).unwrap())
            });
            group.bench_function(format!("decode/{sampling:?}"), |b| {
                b.iter(|| decompress_12bit(black_box(&jpeg)).unwrap())
            });
            group.bench_function(format!("decode_to_8/{sampling:?}"), |b| {
                b.iter(|| decompress(black_box(&jpeg)).unwrap())
            });
        }
        group.finish();
    }
}

criterion_group!(benches, precision);
criterion_main!(benches);

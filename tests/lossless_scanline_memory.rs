//! A lossless scan needs only the previous reconstructed row. Allocating
//! fresh scratch per row or storing complete component planes would exceed
//! these cumulative allocation budgets.
#![cfg(not(target_arch = "wasm32"))]

#[path = "helpers/allocation_bytes.rs"]
mod allocation_bytes;

use libjpeg_turbo_rs::precision::decompress_lossless_arbitrary;
use libjpeg_turbo_rs::{
    compress_16bit, compress_lossless, compress_lossless_arithmetic, decompress, decompress_16bit,
    decompress_16bit_with_limits, DecodeLimits, JpegError, PixelFormat,
};

#[test]
fn byte_output_needs_only_row_scratch() {
    let (width, height) = (320, 240);
    for format in [PixelFormat::Grayscale, PixelFormat::Rgb] {
        let len = width * height * format.bytes_per_pixel();
        let pixels: Vec<u8> = (0..len).map(|i| (i * 53 + i / 113) as u8).collect();
        for arithmetic in [false, true] {
            let jpeg = if arithmetic {
                compress_lossless_arithmetic(&pixels, width, height, format, 1, 0).unwrap()
            } else {
                compress_lossless(&pixels, width, height, format).unwrap()
            };
            let expected = pixels.clone();
            let requested = allocation_bytes::measure_bytes(move || {
                let image = decompress(&jpeg).unwrap();
                assert_eq!(image.data, expected);
            });
            assert!(
                requested <= len + 64 * 1024,
                "{format:?} arithmetic={arithmetic}: {requested} bytes for {len} output"
            );
        }
    }
}

#[test]
fn high_precision_reconstructs_in_the_output() {
    let (width, height) = (320, 240);
    for components in [1, 3] {
        let len = width * height * components;
        let pixels: Vec<u16> = (0..len).map(|i| (i * 13007 + i / 83) as u16).collect();
        for arbitrary in [false, true] {
            let jpeg = compress_16bit(&pixels, width, height, components, 5, 0).unwrap();
            let expected = pixels.clone();
            let requested = allocation_bytes::measure_bytes(move || {
                let image = if arbitrary {
                    decompress_lossless_arbitrary(&jpeg).unwrap()
                } else {
                    decompress_16bit(&jpeg).unwrap()
                };
                assert_eq!(image.data, expected);
            });
            assert!(
                requested <= len * 2 + 64 * 1024,
                "{components} components arbitrary={arbitrary}: {requested} bytes for {} output",
                len * 2
            );
        }
    }
}

#[test]
fn sixteen_bit_memory_limit_counts_one_interleaved_image() {
    let pixels = [
        5u16, 65534, 17, 0, 123, 456, 10000, 20000, 30000, 40000, 50000, 60000,
    ];
    let jpeg = compress_16bit(&pixels, 2, 2, 3, 4, 0).unwrap();
    let mut limits = DecodeLimits {
        max_memory: Some(23),
        ..DecodeLimits::default()
    };
    assert!(matches!(
        decompress_16bit_with_limits(&jpeg, &limits),
        Err(JpegError::LimitExceeded {
            actual: 24,
            limit: 23,
            ..
        })
    ));
    limits.max_memory = Some(24);
    assert_eq!(
        decompress_16bit_with_limits(&jpeg, &limits).unwrap().data,
        pixels
    );
}

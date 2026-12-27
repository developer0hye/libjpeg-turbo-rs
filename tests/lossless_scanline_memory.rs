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

#[test]
fn byte_encoders_do_not_stage_planes_or_an_image_of_differences() {
    let (width, height) = (320, 240);
    for format in [PixelFormat::Rgb, PixelFormat::Grayscale] {
        let len = width * height * format.bytes_per_pixel();
        for arithmetic in [false, true] {
            // Smooth rows give entropy coding enough headroom in the initial
            // reservation. An intermediate plane would consume another len.
            let pixels: Vec<u8> = (0..len).map(|i| (i / 5) as u8).collect();
            let requested = allocation_bytes::measure_bytes(move || {
                let jpeg = if arithmetic {
                    compress_lossless_arithmetic(&pixels, width, height, format, 1, 0)
                } else {
                    compress_lossless(&pixels, width, height, format)
                }
                .unwrap();
                assert!(jpeg.len() > 32);
            });
            // The budget also covers an optional compact copy of the JPEG.
            let budget = if arithmetic { len + len / 2 } else { len / 2 };
            assert!(
                requested <= budget + 8192,
                "{format:?} arithmetic={arithmetic} requested {requested} bytes for {len} samples"
            );
        }
    }
}

#[test]
fn wide_encoders_do_not_stage_planes_or_an_image_of_differences() {
    let (width, height) = (320, 240);
    for components in [3, 1] {
        let len = width * height * components;
        for optimized in [false, true] {
            let pixels: Vec<u16> = (0..len).map(|i| (i / 5) as u16).collect();
            let requested = allocation_bytes::measure_bytes(move || {
                let jpeg = if optimized {
                    libjpeg_turbo_rs::precision::compress_lossless_arbitrary(
                        &pixels, width, height, components, 16, 5, 0,
                    )
                } else {
                    compress_16bit(&pixels, width, height, components, 5, 0)
                }
                .unwrap();
                assert!(jpeg.len() > 32);
            });
            assert!(requested <= (if optimized { len / 2 } else { 4 * len + len / 2 }) + 8192, "{components} components optimized={optimized} requested {requested} bytes for {len} samples");
        }
    }
}

#[test]
fn wide_encoders_reject_dimensions_outside_the_frame_header() {
    for (width, height) in [(65536, 1), (1, 65536), (usize::MAX, 3)] {
        let pixels = vec![0u16; 65536];
        assert!(matches!(
            compress_16bit(&pixels, width, height, 1, 1, 0),
            Err(JpegError::CorruptData(_))
        ));
        assert!(matches!(
            libjpeg_turbo_rs::precision::compress_lossless_arbitrary(
                &pixels, width, height, 1, 16, 1, 0
            ),
            Err(JpegError::CorruptData(_))
        ));
    }
}

#[test]
fn scanline_input_skips_padding_without_allocating_a_flat_copy() {
    let (width, height, nc) = (317, 193, 3);
    let len = width * height * nc;
    let pixels: Vec<u16> = (0..len).map(|i| (i * 1487 + i / 5) as u16).collect();
    let mut padded: Vec<Vec<u16>> = pixels
        .chunks_exact(width * nc)
        .map(|row| row.to_vec())
        .collect();
    for (i, row) in padded.iter_mut().enumerate() {
        row.extend(core::iter::repeat_n(42, i % 17));
    }
    let expected = compress_16bit(&pixels, width, height, nc, 6, 2).unwrap();
    let payload_len = expected.len();
    let requested = allocation_bytes::measure_bytes(move || {
        let rows: Vec<&[u16]> = padded.iter().map(Vec::as_slice).collect();
        let actual = libjpeg_turbo_rs::write_scanlines_16(&rows, width, height, nc, 6, 2).unwrap();
        assert_eq!(actual, expected);
    });
    assert!(
        requested <= 4 * len + payload_len + 16384,
        "scanlines requested {requested} bytes for {len} samples"
    );
}

#[test]
fn scanline_size_and_row_checks_precede_output_allocation() {
    use libjpeg_turbo_rs::write_scanlines_16;
    assert!(matches!(
        write_scanlines_16(&[&[]], usize::MAX, 1, 3, 1, 0),
        Err(JpegError::CorruptData(_))
    ));
    assert!(matches!(
        write_scanlines_16(&[&[0; 6], &[1; 5]], 2, 2, 3, 1, 0),
        Err(JpegError::BufferTooSmall { need: 6, got: 5 })
    ));
}

#[test]
fn flat_lossless_outputs_release_oversized_reservations() {
    let (width, height) = (320, 240);
    let len = 3 * width * height;
    for jpeg in [
        compress_16bit(&vec![32768; len], width, height, 3, 1, 0).unwrap(),
        compress_lossless_arithmetic(&vec![128; len], width, height, PixelFormat::Rgb, 1, 0)
            .unwrap(),
    ] {
        assert!(
            jpeg.capacity() <= 2 * jpeg.len() + 65536,
            "retained {} bytes for {} bytes of JPEG data",
            jpeg.capacity(),
            jpeg.len()
        );
    }
}

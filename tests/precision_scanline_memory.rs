//! The interleaved 12-bit decoder retains at most two iMCU rows and one
//! conversion row per expanded component. Raw planes keep their full padding.
#![cfg(not(target_arch = "wasm32"))]

#[path = "helpers/allocation_bytes.rs"]
mod allocation_bytes;

use libjpeg_turbo_rs::raw_data_12::decompress_raw_12;
use libjpeg_turbo_rs::{
    compress_12bit, decompress_12bit, decompress_12bit_with_limits, DecodeLimits, JpegError,
    Subsampling,
};

#[test]
fn twelve_bit_output_and_only_required_imcu_rows_fit_the_reported_budget() {
    let (w, h) = (317, 237);
    for (sampling, components, plane_samples, expansions) in [
        (Subsampling::S444, 1, 320 * 8, 0),
        (Subsampling::S444, 3, 3 * 320 * 8, 0),
        (Subsampling::S420, 3, 320 * 32 + 2 * 160 * 16, 2),
        (Subsampling::S422, 3, 320 * 8 + 2 * 160 * 8, 2),
        (Subsampling::S440, 3, 320 * 32 + 2 * 320 * 16, 2),
        (Subsampling::S411, 3, 320 * 8 + 2 * 80 * 8, 2),
        (Subsampling::S441, 3, 320 * 32 + 2 * 320 * 8, 2),
        (Subsampling::S410, 3, 320 * 16 + 2 * 80 * 8, 2),
        (Subsampling::S24, 3, 320 * 32 + 2 * 160 * 8, 2),
    ] {
        let samples = w * h * components;
        let pixels: Vec<i16> = (0..samples)
            .map(|i| ((i * 53 + i / 113) & 4095) as i16)
            .collect();
        let jpeg = compress_12bit(&pixels, w, h, components, 85, sampling).unwrap();
        let expected = decompress_12bit(&jpeg).unwrap().data;
        assert_eq!(expected.len(), samples);
        let bytes = (samples + plane_samples + expansions * w) * 2;
        let mut limits = DecodeLimits {
            max_memory: Some(bytes as u64 - 1),
            ..DecodeLimits::default()
        };
        assert!(
            matches!(
                decompress_12bit_with_limits(&jpeg, &limits),
                Err(JpegError::LimitExceeded { what: "estimated decode memory", actual, limit })
                if actual == bytes as u64 && limit == bytes as u64 - 1
            ),
            "{sampling:?}, {components} channel(s), expected {bytes} bytes"
        );
        limits.max_memory = Some(bytes as u64);
        let requested = allocation_bytes::measure_bytes(move || {
            let image = decompress_12bit_with_limits(&jpeg, &limits).unwrap();
            assert_eq!(image.data, expected);
        });
        assert!(
            requested <= bytes + 64 * 1024,
            "{sampling:?} requested {requested} bytes with {bytes} in output and row storage"
        );
    }
}

#[test]
fn raw_output_keeps_every_padded_block() {
    let (w, h) = (17, 67);
    let jpeg = compress_12bit(&vec![2134; w * h * 3], w, h, 3, 100, Subsampling::S420).unwrap();
    let raw = decompress_raw_12(&jpeg).unwrap();
    assert_eq!(raw.plane_widths, [32, 16, 16]);
    assert_eq!(raw.plane_heights, [80, 40, 40]);
    for (plane, expected) in raw.planes.iter().zip([2134, 2048, 2048]) {
        assert!(plane.iter().all(|&sample| sample == expected));
    }
}

/// The 8-bit entry point uses the caller's destination and a single
/// interleaved conversion row. It must preserve the exact 12-to-8 mapping
/// regardless of the component sampling or byte order.
#[test]
fn twelve_to_eight_bit_conversion_fills_the_caller_buffer_by_row() {
    use libjpeg_turbo_rs::{Decoder, PixelFormat};
    let (w, h) = (317, 237);
    for components in [1, 3] {
        let source: Vec<i16> = (0..w * h * components)
            .map(|i| ((i * 153 + i / 37) & 4095) as i16)
            .collect();
        let sampling = if components == 1 {
            Subsampling::S444
        } else {
            Subsampling::S420
        };
        let jpeg = compress_12bit(&source, w, h, components, 85, sampling).unwrap();
        let image = decompress_12bit(&jpeg).unwrap();
        for format in [
            PixelFormat::Rgb,
            PixelFormat::Bgr,
            PixelFormat::Rgba,
            PixelFormat::Bgra,
            PixelFormat::Argb,
            PixelFormat::Abgr,
            PixelFormat::Xrgb,
            PixelFormat::Xbgr,
            PixelFormat::Rgbx,
            PixelFormat::Bgrx,
            PixelFormat::Grayscale,
        ] {
            let bpp = format.bytes_per_pixel();
            let mut expected = vec![255u8; w * h * bpp];
            let scale = |v: i16| (u32::from(v as u16) * 255 / 4095) as u8;
            for (sample, pixel) in image
                .data
                .chunks_exact(components)
                .zip(expected.chunks_exact_mut(bpp))
            {
                let [r, g, b] = if components == 1 {
                    [scale(sample[0]); 3]
                } else {
                    [scale(sample[0]), scale(sample[1]), scale(sample[2])]
                };
                if format == PixelFormat::Grayscale {
                    pixel[0] =
                        ((u32::from(r) * 77 + u32::from(g) * 150 + u32::from(b) * 29) >> 8) as u8;
                } else {
                    pixel[format.red_offset().unwrap()] = r;
                    pixel[format.green_offset().unwrap()] = g;
                    pixel[format.blue_offset().unwrap()] = b;
                }
            }
            let jpeg = jpeg.clone();
            let mut output = vec![0x5b; expected.len() + 7];
            let requested = allocation_bytes::measure_bytes(move || {
                let mut decoder = Decoder::new(&jpeg).unwrap();
                decoder.set_output_format(format);
                assert_eq!(decoder.output_buffer_size().unwrap(), expected.len());
                let info = decoder.decode_image_into(&mut output).unwrap();
                assert_eq!(info.bytes_written, expected.len());
                assert_eq!(output[..expected.len()], expected);
                assert_eq!(output[expected.len()..], [0x5b; 7]);
                assert!(matches!(
                    decoder.decode_image_into(&mut output[..expected.len()-1]),
                    Err(JpegError::BufferTooSmall { need, .. }) if need == expected.len()
                ));
            });
            assert!(
                requested < 128 * 1024,
                "{components} channels to {format:?} allocated {requested}"
            );
        }
    }
}

#[test]
fn tiny_gray_byte_decode_accounts_for_twelve_bit_staging() {
    use libjpeg_turbo_rs::Decoder;
    let jpeg = compress_12bit(&[1729; 64], 8, 8, 1, 85, Subsampling::S444).unwrap();
    // 64 output bytes + 64 i16 samples + 8 i16 row samples.
    // The old 8-bit estimate of 128 bytes would have admitted this decode.
    let limits = DecodeLimits {
        max_memory: Some(207),
        ..DecodeLimits::default()
    };
    let decoder = Decoder::new_with_limits(&jpeg, limits).unwrap();
    assert!(matches!(
        decoder.decode_image(),
        Err(JpegError::LimitExceeded {
            what: "estimated decode memory",
            actual: 208,
            limit: 207
        })
    ));
    let limits = DecodeLimits {
        max_memory: Some(208),
        ..DecodeLimits::default()
    };
    let decoder = Decoder::new_with_limits(&jpeg, limits).unwrap();
    assert_eq!(decoder.decode_image().unwrap().data, [107; 64]);
}

#[test]
fn twelve_bit_encoders_reject_dimensions_that_do_not_fit_the_frame() {
    use libjpeg_turbo_rs::precision::write_scanlines_12;
    use libjpeg_turbo_rs::raw_data_12::compress_raw_12;
    let row = vec![0i16; 65536];
    let s = Subsampling::S444;
    assert!(compress_12bit(&row, 65536, 1, 1, 85, s).is_err());
    assert!(compress_12bit(&row, 1, 65536, 1, 85, s).is_err());
    assert!(write_scanlines_12(&[&row], 65536, 1, 1, 85, s).is_err());
    assert!(compress_raw_12(&[&row], &[65536], &[1], 65536, 1, 85, s).is_err());
    assert!(compress_12bit(&[], usize::MAX, 3, 3, 85, s).is_err());
    assert!(write_scanlines_12(&[&[]], usize::MAX, 1, 3, 85, s).is_err());
}

#[test]
fn twelve_bit_scanline_encoding_does_not_flatten_or_keep_full_color_planes() {
    use libjpeg_turbo_rs::precision::write_scanlines_12;
    let (w, h) = (317usize, 237usize);
    let input: Vec<i16> = (0..w * h * 3)
        .map(|i| ((i * 741 + i / 41) & 4095) as i16)
        .collect();
    let expected = compress_12bit(&input, w, h, 3, 85, Subsampling::S420).unwrap();
    let rows: Vec<_> = input
        .chunks_exact(w * 3)
        .map(|row| {
            let mut padded = row.to_vec();
            padded.extend_from_slice(&[-1; 7]);
            padded
        })
        .collect();
    let blocks = w.div_ceil(16) * h.div_ceil(16) * 6;
    let budget = blocks * 128 + expected.len() * 2 + 128 * 1024;
    let requested = allocation_bytes::measure_bytes(move || {
        let borrowed: Vec<_> = rows.iter().map(Vec::as_slice).collect();
        assert_eq!(
            write_scanlines_12(&borrowed, w, h, 3, 85, Subsampling::S420).unwrap(),
            expected
        );
    });
    assert!(
        requested <= budget,
        "{requested} requested, budget {budget}"
    );
}

#[test]
fn twelve_bit_raw_encoding_reserves_the_block_grid_once() {
    use libjpeg_turbo_rs::raw_data_12::compress_raw_12;
    let (w, h) = (320usize, 240usize);
    let plane: Vec<_> = (0..w * h)
        .map(|i| ((i * 53 + i / 11) & 4095) as i16)
        .collect();
    let expected = compress_12bit(&plane, w, h, 1, 90, Subsampling::S444).unwrap();
    let budget = w * h * 2 + expected.len() * 2 + 64 * 1024;
    let requested = allocation_bytes::measure_bytes(move || {
        assert_eq!(
            compress_raw_12(&[&plane], &[w], &[h], w, h, 90, Subsampling::S444).unwrap(),
            expected
        );
    });
    assert!(
        requested <= budget,
        "{requested} requested, budget {budget}"
    );
}

/// A missing quantization table must be reported before allocating the
/// destination. The SOF still describes a complete, otherwise valid image.
#[test]
fn twelve_bit_byte_decode_validates_tables_before_allocating_output() {
    use libjpeg_turbo_rs::decompress;
    let (width, height) = (317, 237);
    let mut jpeg = compress_12bit(
        &vec![1050; width * height * 3],
        width,
        height,
        3,
        90,
        Subsampling::S420,
    )
    .unwrap();
    let sof = jpeg.windows(2).position(|w| w == [0xff, 0xc1]).unwrap();
    jpeg[sof + 12] = 3; // Y refers to an absent DQT.
    let requested = allocation_bytes::measure_bytes(move || {
        assert!(
            matches!(decompress(&jpeg), Err(JpegError::CorruptData(message)) if message.contains("quant"))
        );
    });
    assert!(
        requested < 64 * 1024,
        "requested {requested} bytes before validating DQT"
    );
}

/// Requesting a prefix still checks the rest of the entropy stream. Only
/// the requested rows and the upsampling context need storage.
#[test]
fn reading_a_prefix_keeps_only_requested_rows() {
    use libjpeg_turbo_rs::precision::read_scanlines_12;
    let (w, h) = (317usize, 237usize);
    let input: Vec<_> = (0..w * h * 3)
        .map(|i| ((i * 53 + i / 109) & 4095) as i16)
        .collect();
    let jpeg = compress_12bit(&input, w, h, 3, 85, Subsampling::S420).unwrap();
    let expected = decompress_12bit(&jpeg).unwrap();
    for count in [0, 1, 15, 16, 17, h, h + 1] {
        let rows = read_scanlines_12(&jpeg, count).unwrap();
        assert_eq!(rows.len(), count.min(h));
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row, &expected.data[i * w * 3..(i + 1) * w * 3]);
        }
    }
    let short = &jpeg[..jpeg.len() * 3 / 4];
    assert!(read_scanlines_12(short, 1).is_err());
    let requested = allocation_bytes::measure_bytes(move || {
        assert_eq!(read_scanlines_12(&jpeg, 1).unwrap().len(), 1);
    });
    assert!(
        requested < 128 * 1024,
        "requested {requested} bytes for one row"
    );
}

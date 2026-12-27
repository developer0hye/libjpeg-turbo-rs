//! Exact SOF11 round trips. libjpeg-turbo rejects arithmetic lossless
//! coding, so the source samples and independently framed restart intervals
//! are the oracles here.
use libjpeg_turbo_rs::{compress_lossless_arithmetic, decompress, JpegError, PixelFormat};

fn check(data: &[u8], width: usize, format: PixelFormat, predictor: u8, pt: u8) {
    let height = data.len() / format.bytes_per_pixel() / width;
    let jpeg = compress_lossless_arithmetic(data, width, height, format, predictor, pt).unwrap();
    let got = decompress(&jpeg).unwrap();
    assert_eq!(
        (got.width, got.height, got.pixel_format),
        (width, height, format)
    );
    assert_eq!(got.data.len(), data.len());
    for (i, (&out, &input)) in got.data.iter().zip(data).enumerate() {
        assert_eq!(
            out,
            (input >> pt) << pt,
            "{format:?} P{predictor} Pt{pt} sample {i}"
        );
    }
}

/// P4-335. Every row adds ±255 to the old encoder's synthetic signed
/// coefficient. The differences themselves fit in nine bits.
#[test]
fn predictor_differences_do_not_accumulate_between_rows() {
    for pair in [[0, 255], [255, 0]] {
        let gray = pair.repeat(260);
        check(&gray, 2, PixelFormat::Grayscale, 1, 0);
        let rgb: Vec<u8> = gray.iter().flat_map(|&g| [127, g, 255 - g]).collect();
        check(&rgb, 2, PixelFormat::Rgb, 1, 0);
    }
}

/// P4-335. The first wrong channel in this photo was red at (354,175).
#[test]
fn arithmetic_photo_preserves_every_channel() {
    let original = decompress(include_bytes!("fixtures/photo_640x480_420.jpg")).unwrap();
    check(&original.data, original.width, PixelFormat::Rgb, 1, 0);
}

#[test]
fn arithmetic_preserves_all_predictors_and_a_point_transform() {
    for format in [PixelFormat::Grayscale, PixelFormat::Rgb] {
        let data: Vec<u8> = (0..17 * 177 * format.bytes_per_pixel())
            .map(|i| (i * 31 + i / 11) as u8)
            .collect();
        for predictor in 1..=7 {
            for pt in [0, 3] {
                check(&data, 17, format, predictor, pt);
            }
        }
    }
}

fn scan_start(bytes: &[u8]) -> (usize, usize) {
    let pos = bytes.windows(2).position(|p| p == [0xff, 0xda]).unwrap();
    let len = u16::from_be_bytes([bytes[pos + 2], bytes[pos + 3]]);
    (pos, pos + 2 + usize::from(len))
}

// Frame the restart sequence by concatenating independently terminated
// SOF11 scan payloads. Every segment begins with fresh statistics and
// midpoint prediction. Numbering wraps before the short final group.
fn restarted(
    pixels: &[u8],
    width: usize,
    format: PixelFormat,
    predictor: u8,
    pt: u8,
    interval: u16,
) -> Vec<u8> {
    let stride = width * format.bytes_per_pixel();
    let encode = |data: &[u8]| {
        compress_lossless_arithmetic(data, width, data.len() / stride, format, predictor, pt)
            .unwrap()
    };
    let frame = encode(pixels);
    let (sos, start) = scan_start(&frame);
    let mut result = frame[..sos].to_vec();
    result.extend_from_slice(&[0xff, 0xdd, 0, 4]);
    result.extend_from_slice(&interval.to_be_bytes());
    result.extend_from_slice(&frame[sos..start]);
    for (n, rows) in pixels.chunks(2 * stride).enumerate() {
        if n > 0 {
            result.extend_from_slice(&[0xff, 0xd0 + ((n - 1) % 8) as u8]);
        }
        let segment = encode(rows);
        result.extend_from_slice(&segment[scan_start(&segment).1..segment.len() - 2]);
    }
    result.extend_from_slice(&[0xff, 0xd9]);
    result
}

/// P4-253. A restart resets both the QM context and prediction.
#[test]
fn arithmetic_restarts_reset_prediction_and_statistics() {
    for format in [PixelFormat::Grayscale, PixelFormat::Rgb] {
        for w in [1, 17, 33] {
            let data: Vec<u8> = (0..w * 21 * format.bytes_per_pixel())
                .map(|i| (i * 67 + i / 29) as u8)
                .collect();
            for predictor in [1, 2, 4, 5, 7] {
                for pt in [0, 2] {
                    let jpeg = restarted(&data, w, format, predictor, pt, (2 * w) as u16);
                    let got = decompress(&jpeg).unwrap();
                    assert_eq!(got.data.len(), data.len());
                    for (i, (&out, &input)) in got.data.iter().zip(&data).enumerate() {
                        assert_eq!(
                            out,
                            (input >> pt) << pt,
                            "{format:?} W{w} P{predictor} Pt{pt} sample {i}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn arithmetic_restarts_require_whole_rows() {
    let jpeg = restarted(&[16; 30], 6, PixelFormat::Grayscale, 1, 0, 5);
    assert!(
        matches!(decompress(&jpeg),Err(JpegError::CorruptData(message)) if message.contains("Invalid restart interval"))
    );
}

/// Files written by v0.10.2 may contain a residual spanning a synthetic
/// signed DC wrap. The original 2×133 image alternates black and white.
#[test]
fn older_arithmetic_images_recover_the_wrapped_difference() {
    let jpeg = include_bytes!("inputs/sof11_wrapped_dc_2x133.jpg");
    let result = decompress(jpeg).unwrap();
    assert_eq!(
        (result.width, result.height, result.pixel_format),
        (2, 133, PixelFormat::Grayscale)
    );
    assert_eq!(result.data, [0, 255].repeat(133));
}

/// Independent entropy check. Every difference fits in an i16, so encoding
/// it as an ordinary DC coefficient with a zero previous value should emit
/// the same payload. Keep the probability contexts between symbols.
#[test]
fn arithmetic_payload_contains_only_the_actual_residuals() {
    use libjpeg_turbo_rs::encode::arithmetic::ArithEncoder;
    for pair in [[0u8, 255], [255, 0]] {
        let data = pair.repeat(260);
        let jpeg =
            compress_lossless_arithmetic(&data, 2, 260, PixelFormat::Grayscale, 1, 0).unwrap();
        let mut reference = ArithEncoder::new(1024);
        for (i, &v) in data.iter().enumerate() {
            let prediction = if i == 0 {
                128
            } else if i % 2 == 0 {
                data[i - 2]
            } else {
                data[i - 1]
            };
            let mut block = [0i16; 64];
            block[0] = i16::from(v) - i16::from(prediction);
            reference.last_dc_val[0] = 0;
            reference.encode_dc_sequential(&block, 0, 0);
        }
        reference.finish();
        assert_eq!(&jpeg[scan_start(&jpeg).1..jpeg.len() - 2], reference.data());
    }
}
#[test]
fn arithmetic_restarts_check_marker_order_and_missing_intervals() {
    let mut jpeg = restarted(&[16; 30], 6, PixelFormat::Grayscale, 1, 0, 12);
    let pos = jpeg.windows(2).position(|p| p == [0xff, 0xd0]).unwrap();
    // Padding FF is allowed before the marker code.
    jpeg.insert(pos, 0xff);
    assert_eq!(decompress(&jpeg).unwrap().data, [16; 30]);
    jpeg[pos + 2] = 0xd5;
    assert!(matches!(decompress(&jpeg), Err(JpegError::CorruptData(_))));
    jpeg[pos + 2] = 0xd9;
    assert!(matches!(decompress(&jpeg), Err(JpegError::CorruptData(_))));
}

/// T.81 D.1.8 permits a short arithmetic payload. Even the initial
/// two-byte read can reach RST0 before the first sample is decoded.
#[test]
fn arithmetic_read_ahead_can_reach_the_restart_on_the_first_row() {
    let data = [128u8, 128, 60, 61];
    let jpeg = restarted(&data, 1, PixelFormat::Grayscale, 1, 0, 2);
    let start = scan_start(&jpeg).1;
    let pos = jpeg.windows(2).position(|p| p == [0xff, 0xd0]).unwrap();
    assert!(pos - start < 2, "first segment has {} bytes", pos - start);
    assert_eq!(decompress(&jpeg).unwrap().data, data);
}

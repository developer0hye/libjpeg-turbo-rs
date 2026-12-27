//! Regression tests for RGB ⇄ YUV conversions without JPEG compression.
#![cfg(not(target_arch = "wasm32"))]

#[path = "helpers/allocation_bytes.rs"]
mod allocation_bytes;
mod helpers;

use libjpeg_turbo_rs::{
    yuv, yuv_plane_height, yuv_plane_width, JpegError, PixelFormat, Subsampling,
};
use std::{path::Path, process::Command};

fn oracle_pixels(oracle: &Path, mode: &str, width: usize, height: usize, input: &[u8]) -> Vec<u8> {
    let file = helpers::TempFile::new("conversion.bin");
    file.write_bytes(input);
    let out = Command::new(oracle)
        .arg(mode)
        .arg(width.to_string())
        .arg(height.to_string())
        .arg(file.path())
        .output()
        .expect("run TurboJPEG");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout.len(), width * height * 3);
    out.stdout
}

fn interleave(rgb: &[u8], format: PixelFormat) -> Vec<u8> {
    let bpp = format.bytes_per_pixel();
    let mut dst = vec![255; rgb.len() / 3 * bpp];
    for (src, pixel) in rgb.chunks_exact(3).zip(dst.chunks_exact_mut(bpp)) {
        pixel[format.red_offset().unwrap()] = src[0];
        pixel[format.green_offset().unwrap()] = src[1];
        pixel[format.blue_offset().unwrap()] = src[2];
    }
    dst
}

// These Rust APIs use round-to-nearest box averages and replicate samples
// for upsampling. TurboJPEG's H2V1/H2V2 encoder alternates its rounding bias.
// Apply the existing Rust sampling rule to C's full-resolution planes.
fn sample(full: &[u8], w: usize, h: usize, sub: Subsampling) -> (Vec<Vec<u8>>, Vec<u8>) {
    let mut planes = Vec::new();
    let mut expanded = Vec::new();
    for (ci, source) in full.chunks_exact(w * h).enumerate() {
        let pw = yuv_plane_width(ci, w, sub);
        let ph = yuv_plane_height(ci, h, sub);
        let dx = yuv_plane_width(0, w, sub) / pw;
        let dy = yuv_plane_height(0, h, sub) / ph;
        let mut plane = Vec::new();
        for y in 0..ph {
            for x in 0..pw {
                let mut sum = dx * dy / 2;
                for row in y * dy..(y + 1) * dy {
                    for col in x * dx..(x + 1) * dx {
                        sum += usize::from(source[row.min(h - 1) * w + col.min(w - 1)]);
                    }
                }
                plane.push((sum / (dx * dy)) as u8);
            }
        }
        for y in 0..h {
            for x in 0..w {
                expanded.push(plane[y / dy * pw + x / dx]);
            }
        }
        planes.push(plane);
    }
    (planes, expanded)
}

#[test]
fn packed_and_planar_conversions_match_turbojpeg_color_math() {
    let Some(oracle) = helpers::c_oracle::yuv_conversion_c_oracle() else {
        assert!(
            std::env::var_os("LIBJPEG_TURBO_PREFIX").is_none(),
            "pinned TurboJPEG development install unavailable"
        );
        eprintln!("SKIP: no TurboJPEG development install");
        return;
    };
    use PixelFormat::*;
    use Subsampling::*;
    for (w, h) in [
        (1, 1),
        (2, 3),
        (15, 4),
        (16, 16),
        (31, 15),
        (65, 33),
        (129, 51),
    ] {
        let rgb: Vec<u8> = (0..w * h * 3)
            .map(|i| (i * 37 + i / 43 + 19 * (i / w)) as u8)
            .collect();
        let full = oracle_pixels(&oracle, "encode", w, h, &rgb);
        for sub in [S444, S420, S422, S440, S411, S441, S410, S24, Unknown] {
            let (planes, expanded) = sample(&full, w, h, sub);
            let packed = planes.concat();
            let decoded = oracle_pixels(&oracle, "decode", w, h, &expanded);
            let borrowed = planes.iter().map(Vec::as_slice).collect::<Vec<_>>();
            for format in [Rgb, Rgba, Bgr, Bgra, Argb, Abgr, Rgbx, Bgrx, Xrgb, Xbgr] {
                let label = format!("{w}x{h} {sub:?} {format:?}");
                let mut source = interleave(&rgb, format);
                if format.bytes_per_pixel() == 4 {
                    // An alpha-first row uses the next pixel's alpha as
                    // padding in the shifted kernel. None of it is color.
                    let pad = match format {
                        Argb | Abgr | Xrgb | Xbgr => 0,
                        _ => 3,
                    };
                    for (i, pixel) in source.chunks_exact_mut(4).enumerate() {
                        pixel[pad] = (i * 73) as u8;
                    }
                }
                assert_eq!(
                    yuv::encode_yuv_planes(&source, w, h, format, sub).unwrap(),
                    planes,
                    "{label}"
                );
                assert_eq!(
                    yuv::encode_yuv(&source, w, h, format, sub).unwrap(),
                    packed,
                    "{label}"
                );
                let expected = interleave(&decoded, format);
                assert_eq!(
                    yuv::decode_yuv_planes(&borrowed, w, h, sub, format).unwrap(),
                    expected,
                    "{label}"
                );
                assert_eq!(
                    yuv::decode_yuv(&packed, w, h, sub, format).unwrap(),
                    expected,
                    "{label}"
                );
            }
        }
    }
}

#[test]
fn rgb_to_yuv_only_needs_row_scratch_beyond_the_output() {
    let (width, height) = (1025, 511);
    for sub in [Subsampling::S420, Subsampling::S444, Subsampling::S24] {
        for packed in [true, false] {
            let pixels = vec![187; width * height * 3];
            let bytes = allocation_bytes::measure_bytes(move || {
                if packed {
                    std::hint::black_box(
                        yuv::encode_yuv(&pixels, width, height, PixelFormat::Rgb, sub).unwrap(),
                    );
                } else {
                    std::hint::black_box(
                        yuv::encode_yuv_planes(&pixels, width, height, PixelFormat::Rgb, sub)
                            .unwrap(),
                    );
                }
            });
            let output: usize = (0..3)
                .map(|ci| yuv_plane_width(ci, width, sub) * yuv_plane_height(ci, height, sub))
                .sum();
            assert!(
                bytes <= output + 16 * width,
                "{sub:?} packed={packed}: {bytes} bytes for {output} output"
            );
        }
    }
}

#[test]
fn short_input_planes_return_an_error() {
    for index in 0..3 {
        let mut planes = [&[0; 32][..], &[0; 8][..], &[0; 8][..]];
        planes[index] = &planes[index][..1];
        let result = yuv::decode_yuv_planes(&planes, 7, 3, Subsampling::S420, PixelFormat::Rgb);
        assert!(matches!(result, Err(JpegError::BufferTooSmall { .. })));
    }
    let gray = yuv::decode_yuv(&[42], 7, 3, Subsampling::S420, PixelFormat::Grayscale);
    assert!(matches!(gray, Err(JpegError::BufferTooSmall { .. })));
}

#[test]
fn borrowed_planes_need_only_the_active_part_of_the_last_luma_row() {
    // The padded luma plane is 8x4. A strided slice can end at the
    // last active pixel of row 3, just like an RGB view at a frame edge.
    let y = [137; 23];
    let chroma = [128; 8];
    let planes = [&y[..], &chroma[..], &chroma[..]];
    let sub = Subsampling::S420;
    for format in [
        PixelFormat::Rgb,
        PixelFormat::Rgba,
        PixelFormat::Grayscale,
        PixelFormat::Rgb565,
    ] {
        let pixels = yuv::decode_yuv_planes(&planes, 7, 3, sub, format).unwrap();
        let expected = match format {
            PixelFormat::Rgb => vec![137; 63],
            PixelFormat::Rgba => [137, 137, 137, 255].repeat(21),
            PixelFormat::Grayscale => vec![137; 21],
            PixelFormat::Rgb565 => 0x8c51u16.to_ne_bytes().repeat(21),
            _ => unreachable!(),
        };
        assert_eq!(pixels, expected, "three planes {format:?}");
        let grayscale = yuv::decode_yuv_planes(&planes[..1], 7, 3, sub, format).unwrap();
        assert_eq!(grayscale, expected, "one plane {format:?}");
    }
    assert!(yuv::decode_yuv_planes(&planes[..1], 7, 3, sub, PixelFormat::Cmyk).is_err());
}

#[test]
fn plane_geometry_is_checked_before_allocating() {
    let sub = Subsampling::S420;
    for (width, height) in [
        (usize::MAX, 1),
        (1, usize::MAX),
        (isize::MAX as usize / 2 + 1, 2),
    ] {
        let result = yuv::decode_yuv_planes(&[&[]], width, height, sub, PixelFormat::Rgb);
        assert!(matches!(result, Err(JpegError::LimitExceeded { .. })));
    }
}

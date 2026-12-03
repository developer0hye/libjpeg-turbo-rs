//! P4-218: exhaustive C-oracle parity tests for strip-based baseline decode.
//!
//! Cross-validates sequential baseline decoding (both `decode_image` and
//! `decode_image_into`) against C `djpeg` (diff == 0) across odd/tiny/non-MCU
//! dimensions, every standard and non-uniform chroma subsampling, single-
//! component `2x2`-sampled grayscale, every pixel format (with independently
//! derived expected bytes from C-decoded RGB/Gray pixels), fast & merged
//! upsampling (including merged RGB565), horizontal cropping across modes,
//! restart markers, DCT methods, and lenient truncation recovery.

#![cfg(not(target_arch = "wasm32"))]

mod helpers;

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use libjpeg_turbo_rs::{
    compress, decompress, decompress_into, decompress_to, output_buffer_size, DctMethod,
    DecodeWarning, Decoder, Encoder, PixelFormat, Subsampling,
};

fn decode_with_djpeg_impl(
    djpeg: &Path,
    jpeg: &[u8],
    extra_args: &[&str],
    allow_warning_exit: bool,
) -> (usize, usize, Vec<u8>) {
    let mut tmp = tempfile::NamedTempFile::new().expect("create temp JPEG");
    tmp.write_all(jpeg).expect("write temp JPEG");
    let output = Command::new(djpeg)
        .args(extra_args)
        .arg(tmp.path())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn djpeg");
    let ok_status: bool = if allow_warning_exit {
        matches!(output.status.code(), Some(0) | Some(2))
    } else {
        output.status.success()
    };
    assert!(
        ok_status,
        "djpeg {:?} failed (code {:?}): {}",
        extra_args,
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    let raw: &[u8] = &output.stdout;
    let mut pos: usize = 0;
    let mut tokens: Vec<String> = Vec::with_capacity(4);
    while tokens.len() < 4 && pos < raw.len() {
        if raw[pos] == b'#' {
            while pos < raw.len() && raw[pos] != b'\n' {
                pos += 1;
            }
        } else if raw[pos].is_ascii_whitespace() {
            pos += 1;
        } else {
            let start: usize = pos;
            while pos < raw.len() && !raw[pos].is_ascii_whitespace() {
                pos += 1;
            }
            tokens.push(String::from_utf8_lossy(&raw[start..pos]).into_owned());
            if tokens.len() == 4 {
                pos += 1;
            }
        }
    }
    assert_eq!(tokens.len(), 4, "malformed PNM header from djpeg");
    let w: usize = tokens[1].parse().expect("width");
    let h: usize = tokens[2].parse().expect("height");
    (w, h, raw[pos..].to_vec())
}

fn decode_with_djpeg(djpeg: &Path, jpeg: &[u8], extra_args: &[&str]) -> (usize, usize, Vec<u8>) {
    decode_with_djpeg_impl(djpeg, jpeg, extra_args, false)
}

fn decode_with_djpeg_allow_warnings(
    djpeg: &Path,
    jpeg: &[u8],
    extra_args: &[&str],
) -> (usize, usize, Vec<u8>) {
    decode_with_djpeg_impl(djpeg, jpeg, extra_args, true)
}

/// Independent reference converter from C `djpeg`'s RGB8 pixels to any packed
/// `PixelFormat` (matching libjpeg-turbo's channel order, 0xFF pad/alpha, and
/// `jdcolor.c`'s 4x4 ordered dither matrix for dithered RGB565).
fn repack_rgb_reference(
    rgb: &[u8],
    w: usize,
    h: usize,
    fmt: PixelFormat,
    dither_565: bool,
) -> Vec<u8> {
    const DITHER_MATRIX: [u32; 4] = [0x0008_020A, 0x0C04_0E06, 0x030B_0109, 0x0F07_0D05];
    let mut out: Vec<u8> = Vec::with_capacity(w * h * fmt.bytes_per_pixel());
    for y in 0..h {
        let mut dither: u32 = DITHER_MATRIX[y & 3];
        for x in 0..w {
            let i: usize = (y * w + x) * 3;
            let (r, g, b): (u8, u8, u8) = (rgb[i], rgb[i + 1], rgb[i + 2]);
            match fmt {
                PixelFormat::Rgb => out.extend_from_slice(&[r, g, b]),
                PixelFormat::Bgr => out.extend_from_slice(&[b, g, r]),
                PixelFormat::Rgba | PixelFormat::Rgbx => out.extend_from_slice(&[r, g, b, 255]),
                PixelFormat::Bgra | PixelFormat::Bgrx => out.extend_from_slice(&[b, g, r, 255]),
                PixelFormat::Xrgb | PixelFormat::Argb => out.extend_from_slice(&[255, r, g, b]),
                PixelFormat::Xbgr | PixelFormat::Abgr => out.extend_from_slice(&[255, b, g, r]),
                PixelFormat::Rgb565 => {
                    let (rp, gp, bp): (u8, u8, u8) = if dither_565 {
                        let d: u8 = (dither & 0xFF) as u8;
                        (
                            r.saturating_add(d),
                            g.saturating_add(d >> 1),
                            b.saturating_add(d),
                        )
                    } else {
                        (r, g, b)
                    };
                    let word: u16 = ((u16::from(rp) >> 3) << 11)
                        | ((u16::from(gp) >> 2) << 5)
                        | (u16::from(bp) >> 3);
                    out.extend_from_slice(&word.to_ne_bytes());
                }
                PixelFormat::Grayscale | PixelFormat::Cmyk => unreachable!(),
            }
            dither = ((dither & 0xFF) << 24) | ((dither >> 8) & 0x00FF_FFFF);
        }
    }
    out
}

fn expand_gray_reference(
    gray: &[u8],
    w: usize,
    h: usize,
    fmt: PixelFormat,
    dither_565: bool,
) -> Vec<u8> {
    let mut rgb: Vec<u8> = Vec::with_capacity(w * h * 3);
    for &v in gray {
        rgb.extend_from_slice(&[v, v, v]);
    }
    repack_rgb_reference(&rgb, w, h, fmt, dither_565)
}

fn make_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            out.push(((x * 13 + y * 7 + 19) % 256) as u8);
            out.push(((x * 5 + y * 17 + 73) % 256) as u8);
            out.push(((x * 23 + y * 3 + 149) % 256) as u8);
        }
    }
    out
}

fn make_gray(w: usize, h: usize) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            out.push(((x * 11 + y * 19 + 37) % 256) as u8);
        }
    }
    out
}

fn find_djpeg(test_name: &str) -> Option<std::path::PathBuf> {
    let djpeg: Option<std::path::PathBuf> = helpers::optional_c_tool("djpeg");
    if djpeg.is_none() {
        eprintln!("SKIP: djpeg not found; skipping C cross-validation in {test_name}");
    }
    djpeg
}

#[test]
fn baseline_strip_matches_djpeg_across_dimensions_and_subsamplings() {
    let dims: &[(usize, usize)] = &[
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 7),
        (7, 5),
        (8, 8),
        (9, 9),
        (15, 17),
        (16, 16),
        (17, 15),
        (31, 33),
        (33, 31),
        (48, 32),
        (63, 49),
    ];
    let subsamplings: &[Subsampling] = &[
        Subsampling::S420,
        Subsampling::S422,
        Subsampling::S444,
        Subsampling::S440,
        Subsampling::S411,
        Subsampling::S441,
        Subsampling::S410,
        Subsampling::S24,
    ];
    let djpeg: Option<std::path::PathBuf> =
        find_djpeg("baseline_strip_matches_djpeg_across_dimensions_and_subsamplings");

    for &(w, h) in dims {
        let rgb: Vec<u8> = make_rgb(w, h);
        for &subsamp in subsamplings {
            let jpeg: Vec<u8> =
                compress(&rgb, w, h, PixelFormat::Rgb, 85, subsamp).expect("encode");
            let owned = decompress_to(&jpeg, PixelFormat::Rgb).expect("decompress_to");
            let size: usize = output_buffer_size(&jpeg, PixelFormat::Rgb).expect("size");
            let mut into_buf: Vec<u8> = vec![0xCCu8; size];
            let info =
                decompress_into(&jpeg, PixelFormat::Rgb, &mut into_buf).expect("decompress_into");
            assert_eq!(info.bytes_written, owned.data.len());
            assert_eq!(
                &into_buf[..info.bytes_written],
                &owned.data[..],
                "{w}x{h} {subsamp:?}: into != owned"
            );

            if let Some(djpeg_path) = djpeg.as_deref() {
                let (cw, ch, c_rgb) = decode_with_djpeg(djpeg_path, &jpeg, &[]);
                assert_eq!((cw, ch), (w, h), "{w}x{h} {subsamp:?}: djpeg dims");
                assert_eq!(
                    owned.data, c_rgb,
                    "{w}x{h} {subsamp:?}: pixel mismatch vs djpeg"
                );
            }
        }

        // Grayscale (L8 and expanded to RGB)
        let gray: Vec<u8> = make_gray(w, h);
        let gray_jpeg: Vec<u8> =
            compress(&gray, w, h, PixelFormat::Grayscale, 85, Subsampling::S444)
                .expect("encode gray");
        for &fmt in &[PixelFormat::Grayscale, PixelFormat::Rgb] {
            let owned = decompress_to(&gray_jpeg, fmt).expect("gray decode");
            let size: usize = output_buffer_size(&gray_jpeg, fmt).expect("size");
            let mut into_buf: Vec<u8> = vec![0x5Au8; size];
            let info = decompress_into(&gray_jpeg, fmt, &mut into_buf).expect("gray into");
            assert_eq!(info.bytes_written, owned.data.len());
            assert_eq!(&into_buf[..info.bytes_written], &owned.data[..]);

            if let Some(djpeg_path) = djpeg.as_deref() {
                let args: &[&str] = if fmt == PixelFormat::Rgb {
                    &["-rgb"]
                } else {
                    &[]
                };
                let (cw, ch, c_px) = decode_with_djpeg(djpeg_path, &gray_jpeg, args);
                assert_eq!((cw, ch), (w, h));
                assert_eq!(owned.data, c_px, "{w}x{h} gray->{fmt:?}: mismatch vs djpeg");
            }
        }
    }
}

#[test]
fn baseline_strip_matches_djpeg_for_upsample_options_and_all_pixel_formats() {
    let w: usize = 63;
    let h: usize = 49;
    let rgb: Vec<u8> = make_rgb(w, h);
    let gray: Vec<u8> = make_gray(w, h);
    let djpeg: Option<std::path::PathBuf> =
        find_djpeg("baseline_strip_matches_djpeg_for_upsample_options_and_all_pixel_formats");

    let formats: &[PixelFormat] = &[
        PixelFormat::Rgb,
        PixelFormat::Bgr,
        PixelFormat::Rgba,
        PixelFormat::Bgra,
        PixelFormat::Rgbx,
        PixelFormat::Bgrx,
        PixelFormat::Xrgb,
        PixelFormat::Xbgr,
        PixelFormat::Argb,
        PixelFormat::Abgr,
        PixelFormat::Rgb565,
    ];

    for &subsamp in &[
        Subsampling::S420,
        Subsampling::S422,
        Subsampling::S444,
        Subsampling::S440,
    ] {
        let jpeg: Vec<u8> = Encoder::new(&rgb, w, h, PixelFormat::Rgb)
            .quality(85)
            .subsampling(subsamp)
            .restart_blocks(7)
            .encode()
            .expect("encode with DRI");

        // Pre-decode both C references (fancy and -nosmooth) once per subsampling.
        let c_fancy_rgb: Option<Vec<u8>> =
            djpeg.as_deref().map(|p| decode_with_djpeg(p, &jpeg, &[]).2);
        let c_nosmooth_rgb: Option<Vec<u8>> = djpeg
            .as_deref()
            .map(|p| decode_with_djpeg(p, &jpeg, &["-nosmooth"]).2);

        for &fast in &[false, true] {
            for &merged in &[false, true] {
                // Merged upsampling applies only to H2V1/H2V2 (4:2:2 and 4:2:0,
                // `jdmaster.c:43-71`), and Rust restricts it to Rgb and
                // non-dithered Rgb565 (`output.rs`, `strip_output.rs`); on
                // 4:4:0 with `fast == false` fancy upsampling remains active.
                for &dither_565 in &[false, true] {
                    for &fmt in formats {
                        if fmt != PixelFormat::Rgb565 && dither_565 {
                            continue;
                        }
                        let mut dec1 = Decoder::new(&jpeg).expect("header");
                        dec1.set_output_format(fmt);
                        dec1.set_fast_upsample(fast);
                        dec1.set_merged_upsample(merged);
                        dec1.set_dither_565(dither_565);
                        let owned = dec1.decode_image().expect("owned");

                        let mut dec2 = Decoder::new(&jpeg).expect("header");
                        dec2.set_output_format(fmt);
                        dec2.set_fast_upsample(fast);
                        dec2.set_merged_upsample(merged);
                        dec2.set_dither_565(dither_565);
                        let sz: usize = dec2.output_buffer_size().expect("size");
                        let mut buf: Vec<u8> = vec![0xEEu8; sz];
                        let info = dec2.decode_image_into(&mut buf).expect("into");
                        assert_eq!(info.bytes_written, owned.data.len());
                        assert_eq!(
                            &buf[..info.bytes_written],
                            &owned.data[..],
                            "{subsamp:?} fast={fast} merged={merged} dither={dither_565} {fmt:?}"
                        );

                        // Independent C-derived expected bytes for every format.
                        let merged_active: bool = merged
                            && matches!(subsamp, Subsampling::S420 | Subsampling::S422)
                            && (fmt == PixelFormat::Rgb
                                || (fmt == PixelFormat::Rgb565 && !dither_565));
                        let use_nosmooth: bool = fast || merged_active;
                        let c_ref: Option<&Vec<u8>> = if use_nosmooth {
                            c_nosmooth_rgb.as_ref()
                        } else {
                            c_fancy_rgb.as_ref()
                        };
                        if let Some(c_rgb) = c_ref {
                            let expected: Vec<u8> =
                                repack_rgb_reference(c_rgb, w, h, fmt, dither_565);
                            assert_eq!(
                                owned.data, expected,
                                "{subsamp:?} fast={fast} merged={merged} dither={dither_565} {fmt:?}: mismatch vs C-derived reference"
                            );
                        }
                    }
                }
            }
        }

        // Cross-check non-dithered merged RGB565 == fast_upsample RGB565 (both box+565).
        if matches!(subsamp, Subsampling::S420 | Subsampling::S422) {
            let mut d_merged = Decoder::new(&jpeg).expect("header");
            d_merged.set_output_format(PixelFormat::Rgb565);
            d_merged.set_merged_upsample(true);
            let mut d_fast = Decoder::new(&jpeg).expect("header");
            d_fast.set_output_format(PixelFormat::Rgb565);
            d_fast.set_fast_upsample(true);
            assert_eq!(
                d_merged.decode_image().expect("merged 565").data,
                d_fast.decode_image().expect("fast 565").data,
                "{subsamp:?}: merged RGB565 must equal fast_upsample RGB565"
            );
        }
    }

    // All pixel formats on grayscale source (including dithered RGB565),
    // verified against independently expanded C `djpeg` grayscale pixels.
    let gray_jpeg: Vec<u8> = Encoder::new(&gray, w, h, PixelFormat::Grayscale)
        .quality(85)
        .restart_blocks(5)
        .encode()
        .expect("encode gray DRI");
    let c_gray: Option<Vec<u8>> = djpeg
        .as_deref()
        .map(|p| decode_with_djpeg(p, &gray_jpeg, &[]).2);
    for &dither_565 in &[false, true] {
        for &fmt in formats {
            if fmt != PixelFormat::Rgb565 && dither_565 {
                continue;
            }
            let mut dec1 = Decoder::new(&gray_jpeg).expect("header");
            dec1.set_output_format(fmt);
            dec1.set_dither_565(dither_565);
            let owned = dec1.decode_image().expect("owned");

            let mut dec2 = Decoder::new(&gray_jpeg).expect("header");
            dec2.set_output_format(fmt);
            dec2.set_dither_565(dither_565);
            let sz: usize = dec2.output_buffer_size().expect("size");
            let mut buf: Vec<u8> = vec![0xDDu8; sz];
            let info = dec2.decode_image_into(&mut buf).expect("into");
            assert_eq!(info.bytes_written, owned.data.len());
            assert_eq!(&buf[..info.bytes_written], &owned.data[..]);

            if let Some(ref cg) = c_gray {
                let expected: Vec<u8> = expand_gray_reference(cg, w, h, fmt, dither_565);
                assert_eq!(
                    owned.data, expected,
                    "gray->{fmt:?} dither={dither_565}: mismatch vs C-derived reference"
                );
            }
        }
    }
}

#[test]
fn baseline_strip_matches_djpeg_with_horizontal_crop_and_dct_methods() {
    let w: usize = 73;
    let h: usize = 51;
    let rgb: Vec<u8> = make_rgb(w, h);
    let gray: Vec<u8> = make_gray(w, h);
    let djpeg: Option<std::path::PathBuf> =
        find_djpeg("baseline_strip_matches_djpeg_with_horizontal_crop_and_dct_methods");

    for &subsamp in &[
        Subsampling::S420,
        Subsampling::S422,
        Subsampling::S444,
        Subsampling::S440,
    ] {
        let jpeg: Vec<u8> = compress(&rgb, w, h, PixelFormat::Rgb, 85, subsamp).expect("encode");
        for &(cx, cw) in &[(0usize, 32usize), (16, 33), (20, 29)] {
            for &(fast, merged) in &[(false, false), (true, false), (false, true)] {
                let mut dec1 = Decoder::new(&jpeg).expect("header");
                dec1.set_crop(cx, cw);
                dec1.set_fast_upsample(fast);
                dec1.set_merged_upsample(merged);
                let owned = dec1.decode_image().expect("owned crop");

                let mut dec2 = Decoder::new(&jpeg).expect("header");
                dec2.set_crop(cx, cw);
                dec2.set_fast_upsample(fast);
                dec2.set_merged_upsample(merged);
                let sz: usize = dec2.output_buffer_size().expect("size");
                let mut buf: Vec<u8> = vec![0x77u8; sz];
                let info = dec2.decode_image_into(&mut buf).expect("into crop");
                assert_eq!(info.bytes_written, owned.data.len());
                assert_eq!(&buf[..info.bytes_written], &owned.data[..]);

                if let Some(djpeg_path) = djpeg.as_deref() {
                    let spec: String = format!("{cw}x{h}+{cx}+0");
                    let use_nosmooth: bool = fast
                        || (merged && matches!(subsamp, Subsampling::S420 | Subsampling::S422));
                    let args: Vec<&str> = if use_nosmooth {
                        vec!["-nosmooth", "-crop", &spec]
                    } else {
                        vec!["-crop", &spec]
                    };
                    let (dw, dh, c_rgb) = decode_with_djpeg(djpeg_path, &jpeg, &args);
                    assert_eq!((dw, dh), (owned.width, owned.height));
                    assert_eq!(
                        owned.data, c_rgb,
                        "{subsamp:?} crop {spec} fast={fast} merged={merged}: mismatch vs djpeg"
                    );
                }
            }
        }
    }

    // Horizontal crop on grayscale (L8 and Gray->RGB)
    let gray_jpeg: Vec<u8> =
        compress(&gray, w, h, PixelFormat::Grayscale, 85, Subsampling::S444).expect("encode gray");
    for &(cx, cw) in &[(0usize, 24usize), (8, 31), (12, 27)] {
        for &fmt in &[PixelFormat::Grayscale, PixelFormat::Rgb] {
            let mut dec1 = Decoder::new(&gray_jpeg).expect("header");
            dec1.set_output_format(fmt);
            dec1.set_crop(cx, cw);
            let owned = dec1.decode_image().expect("gray crop owned");

            let mut dec2 = Decoder::new(&gray_jpeg).expect("header");
            dec2.set_output_format(fmt);
            dec2.set_crop(cx, cw);
            let sz: usize = dec2.output_buffer_size().expect("size");
            let mut buf: Vec<u8> = vec![0x99u8; sz];
            let info = dec2.decode_image_into(&mut buf).expect("gray crop into");
            assert_eq!(info.bytes_written, owned.data.len());
            assert_eq!(&buf[..info.bytes_written], &owned.data[..]);

            if let Some(djpeg_path) = djpeg.as_deref() {
                let spec: String = format!("{cw}x{h}+{cx}+0");
                let args: Vec<&str> = if fmt == PixelFormat::Rgb {
                    vec!["-rgb", "-crop", &spec]
                } else {
                    vec!["-crop", &spec]
                };
                let (dw, dh, c_px) = decode_with_djpeg(djpeg_path, &gray_jpeg, &args);
                assert_eq!((dw, dh), (owned.width, owned.height));
                assert_eq!(
                    owned.data, c_px,
                    "gray->{fmt:?} crop {spec}: mismatch vs djpeg"
                );
            }
        }
    }

    // DCT methods (IsLow, IsFast, Float)
    let jpeg_420: Vec<u8> =
        compress(&rgb, w, h, PixelFormat::Rgb, 85, Subsampling::S420).expect("encode");
    for &(method, flag) in &[
        (DctMethod::IsLow, "int"),
        (DctMethod::IsFast, "fast"),
        (DctMethod::Float, "float"),
    ] {
        let mut dec = Decoder::new(&jpeg_420).expect("header");
        dec.set_dct_method(method);
        let owned = dec.decode_image().expect("dct");
        if let Some(djpeg_path) = djpeg.as_deref() {
            let (_, _, c_rgb) = decode_with_djpeg(djpeg_path, &jpeg_420, &["-dct", flag]);
            assert_eq!(owned.data, c_rgb, "dct={flag} mismatch vs djpeg");
        }
    }
}

#[test]
fn baseline_strip_matches_djpeg_for_non_uniform_chroma_and_gray_2x2() {
    let djpeg: Option<std::path::PathBuf> =
        find_djpeg("baseline_strip_matches_djpeg_for_non_uniform_chroma_and_gray_2x2");

    for &(w, h) in &[(17usize, 19usize), (63, 49)] {
        let rgb: Vec<u8> = make_rgb(w, h);
        // Non-uniform chroma (Y=4x1, Cb=4x1, Cr=1x1) -> StripColorMode::Nearest.
        let jpeg_nu: Vec<u8> = Encoder::new(&rgb, w, h, PixelFormat::Rgb)
            .quality(85)
            .sampling_factors(vec![(4, 1), (4, 1), (1, 1)])
            .encode()
            .expect("encode non-uniform");
        let owned = decompress_to(&jpeg_nu, PixelFormat::Rgb).expect("owned nu");
        let sz: usize = output_buffer_size(&jpeg_nu, PixelFormat::Rgb).expect("size");
        let mut buf: Vec<u8> = vec![0x42u8; sz];
        let info = decompress_into(&jpeg_nu, PixelFormat::Rgb, &mut buf).expect("into nu");
        assert_eq!(&buf[..info.bytes_written], &owned.data[..]);
        if let Some(djpeg_path) = djpeg.as_deref() {
            let (cw, ch, c_rgb) = decode_with_djpeg(djpeg_path, &jpeg_nu, &[]);
            assert_eq!((cw, ch), (w, h));
            assert_eq!(owned.data, c_rgb, "{w}x{h} non-uniform mismatch vs djpeg");
        }

        // Single-component grayscale with 2x2 sampling factors (T.81 A.2.2 non-interleaved).
        let gray: Vec<u8> = make_gray(w, h);
        let jpeg_g22: Vec<u8> = Encoder::new(&gray, w, h, PixelFormat::Grayscale)
            .quality(85)
            .sampling_factors(vec![(2, 2)])
            .encode()
            .expect("encode gray 2x2");
        for &fmt in &[PixelFormat::Grayscale, PixelFormat::Rgb] {
            let owned = decompress_to(&jpeg_g22, fmt).expect("owned gray 2x2");
            let sz: usize = output_buffer_size(&jpeg_g22, fmt).expect("size");
            let mut buf: Vec<u8> = vec![0x33u8; sz];
            let info = decompress_into(&jpeg_g22, fmt, &mut buf).expect("into gray 2x2");
            assert_eq!(&buf[..info.bytes_written], &owned.data[..]);
            if let Some(djpeg_path) = djpeg.as_deref() {
                let args: &[&str] = if fmt == PixelFormat::Rgb {
                    &["-rgb"]
                } else {
                    &[]
                };
                let (cw, ch, c_px) = decode_with_djpeg(djpeg_path, &jpeg_g22, args);
                assert_eq!((cw, ch), (w, h));
                assert_eq!(
                    owned.data, c_px,
                    "{w}x{h} gray 2x2 -> {fmt:?}: mismatch vs djpeg"
                );
            }
        }
    }
}

#[test]
fn baseline_strip_lenient_truncation_matches_djpeg() {
    let w: usize = 64;
    let h: usize = 64;
    let rgb: Vec<u8> = make_rgb(w, h);
    let gray: Vec<u8> = make_gray(w, h);
    let djpeg: Option<std::path::PathBuf> =
        find_djpeg("baseline_strip_lenient_truncation_matches_djpeg");

    for (label, jpeg) in [
        (
            "4:2:0",
            compress(&rgb, w, h, PixelFormat::Rgb, 85, Subsampling::S420).expect("encode"),
        ),
        (
            "4:4:4",
            compress(&rgb, w, h, PixelFormat::Rgb, 85, Subsampling::S444).expect("encode"),
        ),
        (
            "gray",
            compress(&gray, w, h, PixelFormat::Grayscale, 85, Subsampling::S444).expect("encode"),
        ),
    ] {
        // Truncate midway through entropy data
        let cut: usize = jpeg.len() * 2 / 3;
        let truncated: &[u8] = &jpeg[..cut];

        // Strict must fail
        assert!(
            decompress(truncated).is_err(),
            "[{label}] strict decode should refuse truncated stream"
        );

        // Lenient must recover with TruncatedData warning and match djpeg
        let mut dec1 = Decoder::new(truncated).expect("header");
        dec1.set_lenient(true);
        let owned = dec1.decode_image().expect("lenient owned");
        assert!(
            owned
                .warnings
                .iter()
                .any(|w| matches!(w, DecodeWarning::TruncatedData { .. })),
            "[{label}] expected TruncatedData warning, got {:?}",
            owned.warnings
        );

        let mut dec2 = Decoder::new(truncated).expect("header");
        dec2.set_lenient(true);
        let sz: usize = dec2.output_buffer_size().expect("size");
        let mut buf: Vec<u8> = vec![0x11u8; sz];
        let info = dec2.decode_image_into(&mut buf).expect("lenient into");
        assert_eq!(&buf[..info.bytes_written], &owned.data[..]);

        if let Some(djpeg_path) = djpeg.as_deref() {
            let (_, _, c_px) = decode_with_djpeg_allow_warnings(djpeg_path, truncated, &[]);
            assert_eq!(owned.data, c_px, "[{label}] truncated mismatch vs djpeg");
        }
    }
}

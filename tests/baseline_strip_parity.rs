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

/// Probe whether the discovered `djpeg` binary supports `-rgb565` (libjpeg-turbo
/// extension). Fails in CI via `skip_missing_c_capability` when absent; skips
/// only the RGB565 BMP oracle locally so ordinary RGB parity assertions still run.
fn djpeg_with_rgb565(djpeg: Option<&std::path::Path>) -> Option<&std::path::Path> {
    let path = djpeg?;
    let out = Command::new(path)
        .arg("-h")
        .output()
        .expect("run djpeg -h to probe -rgb565 capability");
    let help = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if help.contains("-rgb565") {
        Some(path)
    } else {
        helpers::skip_missing_c_capability("djpeg", "-rgb565");
        None
    }
}

/// Decode a JPEG with C `djpeg -rgb565 -dither <dither_mode> -bmp` (+ `extra_args`)
/// and return top-down RGB8 pixels unpacked from the 24-bpp Windows BMP output.
fn decode_with_djpeg_rgb565_bmp(
    djpeg: &std::path::Path,
    jpeg: &[u8],
    dither_mode: &str,
    extra_args: &[&str],
) -> (usize, usize, Vec<u8>) {
    let mut cmd = Command::new(djpeg);
    cmd.args(extra_args)
        .args(["-rgb565", "-dither", dither_mode, "-bmp"]);
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn djpeg -rgb565 -bmp");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(jpeg)
        .expect("write jpeg to djpeg");
    let out = child.wait_with_output().expect("wait djpeg -rgb565");
    assert!(
        out.status.success(),
        "djpeg {:?} -rgb565 -dither {dither_mode} -bmp failed: {}",
        extra_args,
        String::from_utf8_lossy(&out.stderr)
    );
    let bmp: &[u8] = &out.stdout;
    assert!(bmp.len() >= 54 && &bmp[0..2] == b"BM", "malformed BMP");
    let off: usize = u32::from_le_bytes([bmp[10], bmp[11], bmp[12], bmp[13]]) as usize;
    let w: usize = u32::from_le_bytes([bmp[18], bmp[19], bmp[20], bmp[21]]) as usize;
    let h_raw: i32 = i32::from_le_bytes([bmp[22], bmp[23], bmp[24], bmp[25]]);
    let h: usize = h_raw.unsigned_abs() as usize;
    let bpp: u16 = u16::from_le_bytes([bmp[28], bmp[29]]);
    assert_eq!(bpp, 24, "expected 24-bpp BMP from djpeg -rgb565 -bmp");
    let stride: usize = (w * 3).div_ceil(4) * 4;
    let bottom_up: bool = h_raw > 0;
    let mut rgb: Vec<u8> = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let bmp_row: usize = if bottom_up { h - 1 - y } else { y };
        let row_start: usize = off + bmp_row * stride;
        for x in 0..w {
            let p: usize = row_start + x * 3;
            // BMP stores BGR; emit RGB matching `(r5 << 3, g6 << 2, b5 << 3)`.
            rgb.extend_from_slice(&[bmp[p + 2], bmp[p + 1], bmp[p]]);
        }
    }
    (w, h, rgb)
}

/// Unpack little-endian 16-bit RGB565 pixels into `(r5 << 3, g6 << 2, b5 << 3)`
/// triples matching `djpeg -rgb565 -bmp`'s 24-bpp unpacking (`wrbmp.c`).
fn unpack_rgb565_le_to_rgb8(bytes: &[u8]) -> Vec<u8> {
    let mut rgb: Vec<u8> = Vec::with_capacity((bytes.len() / 2) * 3);
    for px in bytes.chunks_exact(2) {
        let word: u16 = u16::from_le_bytes([px[0], px[1]]);
        let r: u8 = ((word >> 11) as u8) << 3;
        let g: u8 = (((word >> 5) & 0x3F) as u8) << 2;
        let b: u8 = ((word & 0x1F) as u8) << 3;
        rgb.extend_from_slice(&[r, g, b]);
    }
    rgb
}

/// Independent reference converter from C `djpeg`'s RGB8 pixels to any packed
/// non-dithered RGB-family `PixelFormat` (matching libjpeg-turbo's channel
/// order and 0xFF pad/alpha; RGB565 is cross-checked directly against
/// `djpeg -rgb565 -dither none -bmp`).
fn repack_rgb_reference(rgb: &[u8], w: usize, h: usize, fmt: PixelFormat) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(w * h * fmt.bytes_per_pixel());
    for y in 0..h {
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
                PixelFormat::Rgb565 | PixelFormat::Grayscale | PixelFormat::Cmyk => unreachable!(),
            }
        }
    }
    out
}

fn expand_gray_reference(gray: &[u8], w: usize, h: usize, fmt: PixelFormat) -> Vec<u8> {
    let mut rgb: Vec<u8> = Vec::with_capacity(w * h * 3);
    for &v in gray {
        rgb.extend_from_slice(&[v, v, v]);
    }
    repack_rgb_reference(&rgb, w, h, fmt)
}

/// Pack RGB8 triples into little-endian RGB565 bytes to verify merged RGB565's
/// byte order across both little- and big-endian targets.
fn pack_rgb_to_rgb565_le(rgb: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity((rgb.len() / 3) * 2);
    for px in rgb.chunks_exact(3) {
        let word: u16 = ((u16::from(px[0]) >> 3) << 11)
            | ((u16::from(px[1]) >> 2) << 5)
            | (u16::from(px[2]) >> 3);
        out.extend_from_slice(&word.to_le_bytes());
    }
    out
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
    let djpeg_565: Option<&std::path::Path> = djpeg_with_rgb565(djpeg.as_deref());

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

        // Pre-decode C references (fancy / -nosmooth RGB8 and -rgb565 -dither none -bmp)
        // once per subsampling.
        let c_fancy_rgb: Option<Vec<u8>> =
            djpeg.as_deref().map(|p| decode_with_djpeg(p, &jpeg, &[]).2);
        let c_nosmooth_rgb: Option<Vec<u8>> = djpeg
            .as_deref()
            .map(|p| decode_with_djpeg(p, &jpeg, &["-nosmooth"]).2);
        let c_fancy_565: Option<Vec<u8>> =
            djpeg_565.map(|p| decode_with_djpeg_rgb565_bmp(p, &jpeg, "none", &[]).2);
        let c_nosmooth_565: Option<Vec<u8>> =
            djpeg_565.map(|p| decode_with_djpeg_rgb565_bmp(p, &jpeg, "none", &["-nosmooth"]).2);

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

                        let merged_active: bool = merged
                            && matches!(subsamp, Subsampling::S420 | Subsampling::S422)
                            && (fmt == PixelFormat::Rgb
                                || (fmt == PixelFormat::Rgb565 && !dither_565));
                        let use_nosmooth: bool = fast || merged_active;

                        if fmt == PixelFormat::Rgb565 && dither_565 {
                            // Ordered-dithered RGB565 has pre-existing color.rs
                            // divergences vs C `djpeg -rgb565 -dither ordered`
                            // (P4-290). Verify exact parity against the
                            // whole-frame `output.rs` path (reached via full
                            // vertical crop) rather than duplicating Rust's
                            // dither formula.
                            let mut dec_wf = Decoder::new(&jpeg).expect("header");
                            dec_wf.set_output_format(fmt);
                            dec_wf.set_fast_upsample(fast);
                            dec_wf.set_merged_upsample(merged);
                            dec_wf.set_dither_565(true);
                            dec_wf.set_crop_region(0, 0, w, h);
                            let whole_frame = dec_wf.decode_image().expect("whole-frame dither");
                            assert_eq!(
                                owned.data, whole_frame.data,
                                "{subsamp:?} fast={fast} merged={merged} dither=true Rgb565: strip != whole-frame"
                            );
                        } else if fmt == PixelFormat::Rgb565 {
                            // Compare against C's actual `djpeg -rgb565 -dither none -bmp`
                            // output, plus verify LE byte order for merged RGB565.
                            let c_565_ref: Option<&Vec<u8>> = if use_nosmooth {
                                c_nosmooth_565.as_ref()
                            } else {
                                c_fancy_565.as_ref()
                            };
                            if let Some(c_rgb565_unpacked) = c_565_ref {
                                let unpacked: Vec<u8> = unpack_rgb565_le_to_rgb8(&owned.data);
                                assert_eq!(
                                    &unpacked, c_rgb565_unpacked,
                                    "{subsamp:?} fast={fast} merged={merged} Rgb565: mismatch vs djpeg -rgb565 -dither none -bmp"
                                );
                            }
                            if let Some(c_rgb) = if use_nosmooth {
                                c_nosmooth_rgb.as_ref()
                            } else {
                                c_fancy_rgb.as_ref()
                            } {
                                assert_eq!(
                                    owned.data,
                                    pack_rgb_to_rgb565_le(c_rgb),
                                    "{subsamp:?} fast={fast} merged={merged} Rgb565: LE byte order mismatch"
                                );
                            }
                        } else {
                            let c_ref: Option<&Vec<u8>> = if use_nosmooth {
                                c_nosmooth_rgb.as_ref()
                            } else {
                                c_fancy_rgb.as_ref()
                            };
                            if let Some(c_rgb) = c_ref {
                                let expected: Vec<u8> = repack_rgb_reference(c_rgb, w, h, fmt);
                                assert_eq!(
                                    owned.data, expected,
                                    "{subsamp:?} fast={fast} merged={merged} {fmt:?}: mismatch vs C-derived reference"
                                );
                            }
                        }
                    }
                }
            }
        }

        // Cross-check non-dithered merged RGB565 == fast_upsample RGB565 raw bytes
        // (both produce little-endian RGB565 independent of upsampling mode).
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
                "{subsamp:?}: merged RGB565 raw bytes must equal fast_upsample RGB565"
            );
        }

        // Independent C oracle for ordered-dithered RGB565: a mid-range YCbCr
        // fixture (values in 64..=192) never hits the negative-channel clipping
        // divergence tracked in P4-290, so our dither matrix, row index, and
        // rotation must match `djpeg -rgb565 -dither ordered -bmp` with diff=0.
        if let Some(p) = djpeg_565 {
            let mut mid_rgb: Vec<u8> = Vec::with_capacity(w * h * 3);
            for y in 0..h {
                for x in 0..w {
                    mid_rgb.push((64 + (x * 7 + y * 5) % 129) as u8);
                    mid_rgb.push((64 + (x * 3 + y * 11) % 129) as u8);
                    mid_rgb.push((64 + (x * 13 + y * 2) % 129) as u8);
                }
            }
            let mid_jpeg: Vec<u8> =
                compress(&mid_rgb, w, h, PixelFormat::Rgb, 85, subsamp).expect("encode mid");
            for &fast in &[false, true] {
                let mut dec = Decoder::new(&mid_jpeg).expect("header");
                dec.set_output_format(PixelFormat::Rgb565);
                dec.set_fast_upsample(fast);
                dec.set_dither_565(true);
                let sz: usize = dec.output_buffer_size().expect("size");
                let mut buf: Vec<u8> = vec![0xAAu8; sz];
                dec.decode_image_into(&mut buf).expect("mid ordered dither");
                let args: &[&str] = if fast { &["-nosmooth"] } else { &[] };
                let (_, _, c_ordered) = decode_with_djpeg_rgb565_bmp(p, &mid_jpeg, "ordered", args);
                assert_eq!(
                    unpack_rgb565_le_to_rgb8(&buf),
                    c_ordered,
                    "{subsamp:?} fast={fast}: ordered-dithered RGB565 mismatch vs djpeg -rgb565 -dither ordered -bmp"
                );
            }
        }
    }

    // All pixel formats on grayscale source: non-dithered formats verified
    // against C `djpeg` (and `djpeg -rgb565 -dither none -bmp` for Rgb565);
    // ordered-dithered RGB565 verified against the whole-frame path (P4-290).
    let gray_jpeg: Vec<u8> = Encoder::new(&gray, w, h, PixelFormat::Grayscale)
        .quality(85)
        .restart_blocks(5)
        .encode()
        .expect("encode gray DRI");
    let c_gray: Option<Vec<u8>> = djpeg
        .as_deref()
        .map(|p| decode_with_djpeg(p, &gray_jpeg, &[]).2);
    let c_gray_565: Option<Vec<u8>> =
        djpeg_565.map(|p| decode_with_djpeg_rgb565_bmp(p, &gray_jpeg, "none", &[]).2);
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

            if fmt == PixelFormat::Rgb565 && dither_565 {
                let mut dec_wf = Decoder::new(&gray_jpeg).expect("header");
                dec_wf.set_output_format(fmt);
                dec_wf.set_dither_565(true);
                dec_wf.set_crop_region(0, 0, w, h);
                let whole_frame = dec_wf.decode_image().expect("whole-frame gray dither");
                assert_eq!(
                    owned.data, whole_frame.data,
                    "gray->Rgb565 dither=true: strip != whole-frame"
                );
            } else if fmt == PixelFormat::Rgb565 {
                if let Some(ref c565) = c_gray_565 {
                    let unpacked: Vec<u8> = unpack_rgb565_le_to_rgb8(&owned.data);
                    assert_eq!(
                        &unpacked, c565,
                        "gray->Rgb565: mismatch vs djpeg -rgb565 -dither none -bmp"
                    );
                }
            } else if let Some(ref cg) = c_gray {
                let expected: Vec<u8> = expand_gray_reference(cg, w, h, fmt);
                assert_eq!(
                    owned.data, expected,
                    "gray->{fmt:?}: mismatch vs C-derived reference"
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

        let mut dec_into = Decoder::new(&jpeg_420).expect("header");
        dec_into.set_dct_method(method);
        let sz: usize = dec_into.output_buffer_size().expect("size");
        let mut into_buf: Vec<u8> = vec![0x77u8; sz];
        let info = dec_into.decode_image_into(&mut into_buf).expect("dct into");
        assert_eq!(&into_buf[..info.bytes_written], &owned.data[..]);

        // Strip output must match the whole-frame `output.rs` path (reached via
        // full vertical crop) bit-for-bit for every DCT method.
        let mut dec_wf = Decoder::new(&jpeg_420).expect("header");
        dec_wf.set_dct_method(method);
        dec_wf.set_crop_region(0, 0, w, h);
        let whole_frame = dec_wf.decode_image().expect("dct whole-frame");
        assert_eq!(
            owned.data, whole_frame.data,
            "dct={flag}: strip != whole-frame"
        );

        if let Some(djpeg_path) = djpeg.as_deref() {
            let (_, _, c_rgb) = decode_with_djpeg(djpeg_path, &jpeg_420, &["-dct", flag]);
            if method == DctMethod::Float {
                // C's x86_64 `jidctflt-sse2.asm` can differ by +-1 on a chroma
                // float-IDCT rounding boundary (+-2 in B via 1.772 * dCb):
                // measured max_diff = 0 on aarch64 (scalar `jidctflt.c`),
                // measured max_diff = 2 (4 / 11,169 bytes) on x86_64 SSE2.
                assert_eq!(owned.data.len(), c_rgb.len(), "dct=float length mismatch");
                let max_diff: u8 = owned
                    .data
                    .iter()
                    .zip(c_rgb.iter())
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                assert!(
                    max_diff <= 2,
                    "dct=float max_diff={max_diff} vs djpeg (expected <= 2)"
                );
            } else {
                assert_eq!(owned.data, c_rgb, "dct={flag} mismatch vs djpeg");
            }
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

/// A narrow gray picture decodes several strips at a time, and rows without
/// padding are converted together. These pictures take more than one such
/// step, and end with a whole or a cut strip. Half of them have Huffman tables
/// of their own.
#[test]
fn narrow_gray_pictures_match_djpeg() {
    let djpeg: Option<std::path::PathBuf> = find_djpeg("narrow_gray_pictures_match_djpeg");
    let djpeg_565: Option<&std::path::Path> = djpeg_with_rgb565(djpeg.as_deref());
    for &(w, h, sampling, is_optimized) in &[
        (1usize, 600usize, (1u8, 1u8), false),
        (3, 1500, (1, 2), true),
        (7, 1025, (1, 1), true),
        (8, 512, (1, 1), false),
        (8, 1100, (1, 1), true),
        (8, 1101, (1, 2), true),
        (16, 292, (2, 2), false),
        (24, 200, (1, 1), false),
        (24, 203, (1, 2), true),
        (40, 211, (2, 2), true),
        (48, 97, (2, 1), true),
        (64, 211, (1, 1), false),
        (120, 99, (1, 1), true),
    ] {
        let gray: Vec<u8> = make_gray(w, h);
        let jpeg: Vec<u8> = Encoder::new(&gray, w, h, PixelFormat::Grayscale)
            .quality(85)
            .sampling_factors(vec![sampling])
            .optimize_huffman(is_optimized)
            .restart_blocks(17)
            .encode()
            .expect("encode narrow gray");
        let c_gray: Option<Vec<u8>> = djpeg
            .as_deref()
            .map(|path| decode_with_djpeg(path, &jpeg, &[]).2);
        for &(fmt, dither_565) in &[
            (PixelFormat::Grayscale, false),
            (PixelFormat::Rgb, false),
            (PixelFormat::Bgra, false),
            (PixelFormat::Rgb565, false),
            (PixelFormat::Rgb565, true),
        ] {
            let decode = |is_whole_frame: bool| -> Vec<u8> {
                let mut decoder = Decoder::new(&jpeg).expect("header");
                decoder.set_output_format(fmt);
                decoder.set_dither_565(dither_565);
                if is_whole_frame {
                    decoder.set_crop_region(0, 0, w, h);
                }
                decoder.decode_image().expect("decode narrow gray").data
            };
            let strips: Vec<u8> = decode(false);
            let what: String = format!("{w}x{h} {sampling:?} gray->{fmt:?} dither={dither_565}");
            assert!(strips == decode(true), "{what}: strips != whole frame");
            match (&c_gray, fmt) {
                (_, PixelFormat::Rgb565) => {
                    // C's ordered dithering differs for gray pictures (P4-290).
                    if let Some(path) = djpeg_565.filter(|_| !dither_565) {
                        let c = decode_with_djpeg_rgb565_bmp(path, &jpeg, "none", &[]).2;
                        assert!(unpack_rgb565_le_to_rgb8(&strips) == c, "{what}: != djpeg");
                    }
                }
                (None, _) => {}
                (Some(c), PixelFormat::Grayscale) => assert!(strips == *c, "{what}: != djpeg"),
                (Some(c), _) => assert!(
                    strips == expand_gray_reference(c, w, h, fmt),
                    "{what}: != djpeg"
                ),
            }
        }
        // A crop leaves samples between the rows.
        if w >= 24 {
            for &fmt in &[PixelFormat::Grayscale, PixelFormat::Rgb] {
                let decode = |rows: Option<usize>| -> Vec<u8> {
                    let mut decoder = Decoder::new(&jpeg).expect("header");
                    decoder.set_output_format(fmt);
                    match rows {
                        Some(rows) => decoder.set_crop_region(16, 0, w - 16, rows),
                        None => decoder.set_crop(16, w - 16),
                    }
                    decoder.decode_image().expect("decode cropped gray").data
                };
                assert!(
                    decode(None) == decode(Some(h)),
                    "{w}x{h} cropped to {fmt:?}"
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

//! Fuzz Smoke (2026-12-23/24) and P4-161. Each component can have its own
//! sampling grid, including the first and fourth components.
mod helpers;

use helpers::c_oracle::{decode_with_cmyk_c_oracle, ycbcr_decode_c_oracle, CYcbcrRequest};
use libjpeg_turbo_rs::{
    ColorSpace, Decoder, Encoder, JpegError, PixelFormat, ScalingFactor, Subsampling,
};

fn pixels() -> Vec<u8> {
    (0..97 * 53 * 4)
        .map(|i: usize| ((i * 37 + i / 11 + 13 * (i / 388)) % 251) as u8)
        .collect()
}

fn cmyk(factors: [(u8, u8); 4], progressive: bool) -> Vec<u8> {
    Encoder::new(&pixels(), 97, 53, PixelFormat::Cmyk)
        .quality(87)
        .sampling_factors(factors.to_vec())
        .progressive(progressive)
        .encode()
        .expect("encode four-component image")
}

#[test]
fn independent_sampling_decodes_every_row() {
    let jpeg = cmyk([(2, 2), (1, 1), (1, 1), (1, 1)], true);
    for format in [PixelFormat::Cmyk, PixelFormat::Rgb, PixelFormat::Rgba] {
        let mut decoder = Decoder::new(&jpeg).unwrap();
        decoder.set_output_format(format);
        let image = decoder.decode_image().unwrap();
        assert_eq!((image.width, image.height), (97, 53));
        assert_eq!(image.data.len(), 97 * 53 * format.bytes_per_pixel());
        assert!(image.warnings.is_empty());
        if format == PixelFormat::Rgb {
            let djpeg = require_c_tool!("djpeg");
            let (w, h, rgb) = helpers::decode_with_c_djpeg(&djpeg, &jpeg, "cmyk_progressive_k");
            assert_eq!((w, h), (97, 53));
            helpers::assert_pixels_identical(&image.data, &rgb, w, h, 3, "P4-161 djpeg RGB");
        }
    }
}

#[test]
fn four_component_fractional_sampling_is_an_error() {
    // The failed API-sequence inputs had a 2x1 component under a 3x2
    // maximum. The fractional ratio should be refused before entropy decode.
    let mut jpeg = cmyk([(2, 1), (1, 1), (1, 1), (1, 1)], true);
    let sof = jpeg.windows(2).position(|s| s == [0xff, 0xc2]).unwrap();
    jpeg[sof + 14] = 0x32;
    for lenient in [false, true] {
        let mut decoder = Decoder::new(&jpeg).unwrap();
        decoder.set_lenient(lenient);
        let result = decoder.decode_image();
        assert!(
            matches!(result, Err(JpegError::Unsupported(ref reason)) if reason.contains("fractional"))
        );
    }
    if let Some(oracle) = ycbcr_decode_c_oracle() {
        let err = decode_with_cmyk_c_oracle(
            &oracle,
            &jpeg,
            &CYcbcrRequest {
                scale: (1, 1),
                fancy: true,
                crop: None,
            },
        )
        .unwrap_err();
        assert!(err.to_lowercase().contains("fractional"), "{err}");
    }
}

#[test]
fn cmyk_and_ycck_match_libjpeg_per_component() {
    let Some(oracle) = ycbcr_decode_c_oracle() else {
        assert!(!helpers::is_ci(), "CI needs the libjpeg development files");
        eprintln!("SKIP: no libjpeg development files");
        return;
    };
    let mut files = Vec::new();
    for factors in [
        [(2, 2), (1, 1), (1, 1), (1, 1)],
        [(2, 2), (2, 1), (1, 1), (1, 2)],
        [(1, 1), (1, 1), (1, 1), (3, 2)],
        [(1, 2), (2, 1), (2, 2), (1, 1)],
    ] {
        for progressive in [true, false] {
            files.push((
                format!("CMYK {factors:?} progressive={progressive}"),
                cmyk(factors, progressive),
            ));
        }
    }
    for sampling in [Subsampling::S420, Subsampling::S422, Subsampling::S440] {
        let jpeg =
            libjpeg_turbo_rs::compress(&pixels(), 97, 53, PixelFormat::Cmyk, 87, sampling).unwrap();
        files.push((format!("CMYK {sampling:?}"), jpeg.clone()));
        // The encoder stores CMYK directly. Reinterpret the four planes as
        // Y, Cb, Cr, K with the Adobe transform that selects YCCK in both
        // decoders, so conversion and upsampling get checked together.
        let mut ycck = jpeg;
        let adobe = ycck.windows(5).position(|bytes| bytes == b"Adobe").unwrap();
        assert_eq!(ycck[adobe + 11], 0);
        ycck[adobe + 11] = 2;
        assert_eq!(
            Decoder::new(&ycck).unwrap().jpeg_color_space(),
            ColorSpace::Ycck
        );
        files.push((format!("YCCK {sampling:?}"), ycck));
    }
    for (label, jpeg) in files {
        for scale in [(1, 1), (1, 8), (1, 4), (3, 8), (1, 2), (3, 4), (2, 1)] {
            for fancy in [true, false] {
                let crops = match scale {
                    (1, 1) => &[None, Some((17, 0, 33, 53)), Some((0, 2, 2, 9))][..],
                    (1, 2) => &[None, Some((9, 1, 21, 17)), Some((0, 1, 4, 5))][..],
                    _ => &[None][..],
                };
                for &crop in crops {
                    let case = format!("{label} scale={scale:?} fancy={fancy} crop={crop:?}");
                    let req = CYcbcrRequest { scale, fancy, crop };
                    let (w, h, expected) = decode_with_cmyk_c_oracle(&oracle, &jpeg, &req)
                        .unwrap_or_else(|err| panic!("{case}: {err}"));
                    let mut decoder = Decoder::new(&jpeg).unwrap();
                    decoder.set_output_format(PixelFormat::Cmyk);
                    decoder.set_scale(ScalingFactor::try_new(scale.0, scale.1).unwrap());
                    decoder.set_fast_upsample(!fancy);
                    if let Some((x, y, width, height)) = crop {
                        decoder.set_crop_region(x, y, width, height);
                    }
                    let image = decoder
                        .decode_image()
                        .unwrap_or_else(|err| panic!("{case}: {err}"));
                    assert_eq!((image.width, image.height), (w, h), "{case}");
                    helpers::assert_pixels_identical(&image.data, &expected, w, h, 4, &case);
                }
            }
        }
    }
}

#[test]
fn default_memory_estimate_counts_cmyk_and_every_expanded_plane() {
    let jpeg = cmyk([(2, 2), (1, 1), (1, 1), (1, 1)], false);
    // Four native planes, three expanded planes, and four bytes of CMYK.
    let estimate = 97 * 53 * (4 + 3 + 4);
    let mut decoder = Decoder::new(&jpeg).unwrap();
    decoder.set_max_memory(estimate - 1);
    let rejected = decoder.decode_image();
    assert!(
        matches!(rejected, Err(ref err) if err.to_string().contains("estimated decode memory"))
    );
    decoder.set_max_memory(estimate);
    let image = decoder.decode_image().unwrap();
    assert_eq!(image.data.len(), 97 * 53 * 4);
    if let Some(oracle) = ycbcr_decode_c_oracle() {
        let (_, _, expected) = decode_with_cmyk_c_oracle(
            &oracle,
            &jpeg,
            &CYcbcrRequest {
                scale: (1, 1),
                fancy: true,
                crop: None,
            },
        )
        .unwrap();
        helpers::assert_pixels_identical(&image.data, &expected, 97, 53, 4, "CMYK at memory limit");
    }
}

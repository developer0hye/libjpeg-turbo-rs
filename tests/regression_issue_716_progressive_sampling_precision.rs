//! Issue #716 / P4-291: `ProgressiveDecoder::output()` panicked in
//! `assemble_4_component` on a corrupt SOF2.
//!
//! The fuzz seed (`crash-686a283e…`, Fuzz Smoke run 46794515992 on the
//! v0.10.0 commit) declares a 272x768, 16-bit, four-component progressive
//! frame whose fourth component is sampled 4x4 while the others are 1x2 /
//! 1x1. Two independent gaps let it reach the panic:
//!
//! 1. **Precision.** `ProgressiveDecoder` accepted any SOF precision, although
//!    it decodes only 8-bit samples (its output says `precision: 8`).
//!    Upstream `jdinput.c` `initial_setup` raises `JERR_BAD_PRECISION` for a
//!    DCT frame whose precision is not 8 or 12; `djpeg` prints
//!    `Unsupported JPEG data precision 16` for this frame.
//! 2. **Sampling.** `assemble_4_component` indexed every component plane as
//!    if it were at full resolution. Any component sampled below the frame
//!    maximum has a smaller plane, so the index ran off its end. The same
//!    stream at 8-bit precision, which `djpeg` decodes, panicked the same way.
//!
//! The seed itself carries 41 bytes of SOF padding that `djpeg` refuses with
//! `Bogus marker length` (`JERR_BAD_LENGTH`) before it reaches either check;
//! that parser leniency is tracked separately (P4-292, #723). The tests below
//! therefore also run the seed with a conforming SOF length, which is the
//! form in which `djpeg` reaches the precision and sampling decisions.

#![cfg(not(target_family = "wasm"))]

mod helpers;

use libjpeg_turbo_rs::{Decoder, JpegError, PixelFormat, ProgressiveDecoder};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::process::Command;

/// The 522-byte seed exactly as Fuzz Smoke saved it.
const CRASH_SEED: &[u8] = include_bytes!(
    "../fuzz/corpus/fuzz_progressive_decoder/crash-686a283e7d1e077824baae7cabc451f3dc0aa6e5"
);

/// Offset of the SOF2 marker (`FF C2`) in `data`.
fn sof2_offset(data: &[u8]) -> usize {
    data.windows(2)
        .position(|w| w == [0xFF, 0xC2])
        .expect("seed has an SOF2 marker")
}

/// The seed with its SOF2 length cut to `8 + 3 * Nc` and the padding bytes
/// removed, so stock `djpeg` gets past `get_sof`'s `JERR_BAD_LENGTH` check.
fn with_conforming_sof_length(data: &[u8]) -> Vec<u8> {
    let sof: usize = sof2_offset(data);
    let declared: usize = u16::from_be_bytes([data[sof + 2], data[sof + 3]]) as usize;
    let num_components: usize = data[sof + 9] as usize;
    let conforming: usize = 8 + 3 * num_components;
    assert!(declared > conforming, "seed's SOF2 carries padding");
    let mut out: Vec<u8> = Vec::with_capacity(data.len());
    out.extend_from_slice(&data[..sof + 2]);
    out.extend_from_slice(&(conforming as u16).to_be_bytes());
    out.extend_from_slice(&data[sof + 4..sof + 2 + conforming]);
    out.extend_from_slice(&data[sof + 2 + declared..]);
    out
}

/// `data` with the SOF2 precision byte replaced.
fn with_precision(data: &[u8], precision: u8) -> Vec<u8> {
    let mut out: Vec<u8> = data.to_vec();
    let sof: usize = sof2_offset(&out);
    out[sof + 4] = precision;
    out
}

/// The call sequence of `fuzz/fuzz_targets/fuzz_progressive_decoder.rs`,
/// returning where it stopped. A panic anywhere fails the calling test.
fn run_fuzz_sequence(data: &[u8]) -> Result<(), JpegError> {
    let decoder: Decoder<'_> = Decoder::new(data)?;
    let (width, height): (u64, u64) = (
        u64::from(decoder.header().width),
        u64::from(decoder.header().height),
    );
    assert!(width > 0 && height > 0 && width * height <= 1_048_576);
    drop(decoder);
    let mut progressive: ProgressiveDecoder = ProgressiveDecoder::new(data)?;
    while progressive.consume_input().unwrap_or(false) {}
    progressive.output().map(|_| ())
}

/// Run stock `djpeg` on `data`; `None` when it is not installed.
fn djpeg_stderr_and_status(data: &[u8], label: &str) -> Option<(String, i32)> {
    let Some(djpeg) = helpers::djpeg_path() else {
        assert!(
            !helpers::is_ci(),
            "CI requires djpeg for the C half of this test"
        );
        return None;
    };
    let input: helpers::TempFile = helpers::TempFile::new(&format!("issue716_{label}.jpg"));
    input.write_bytes(data);
    let output: helpers::TempFile = helpers::TempFile::new(&format!("issue716_{label}.ppm"));
    let result: std::process::Output = Command::new(&djpeg)
        .arg("-outfile")
        .arg(output.path())
        .arg(input.path())
        .output()
        .expect("run djpeg");
    Some((
        String::from_utf8_lossy(&result.stderr).into_owned(),
        result.status.code().expect("djpeg exited normally"),
    ))
}

/// Issue #716: the seed, byte for byte, through the fuzz target's sequence.
/// Which error comes first is not pinned here: today it is the precision,
/// but djpeg stops earlier, on the SOF length (P4-292, #723), and fixing that
/// must not fail this test. The precision refusal is pinned below on the
/// conforming-length form.
#[test]
fn issue_716_crash_seed_returns_err_through_the_fuzz_sequence() {
    let outcome: Result<(), JpegError> = run_fuzz_sequence(CRASH_SEED);
    assert!(
        outcome.is_err(),
        "the corrupt 16-bit frame decoded: {outcome:?}"
    );
}

/// Issue #716: a DCT frame is 8- or 12-bit (`jdinput.c` `initial_setup`).
/// `ProgressiveDecoder` must refuse every other precision at construction,
/// the way `jpeg_read_header` does, instead of decoding the coefficients
/// through its 8-bit pipeline.
#[test]
fn issue_716_progressive_decoder_refuses_precisions_djpeg_refuses() {
    let conforming: Vec<u8> = with_conforming_sof_length(CRASH_SEED);
    for precision in [0u8, 1, 2, 7, 9, 11, 13, 15, 16, 17, 255] {
        let data: Vec<u8> = with_precision(&conforming, precision);
        match ProgressiveDecoder::new(&data) {
            Err(JpegError::Unsupported(msg)) => assert!(
                msg.contains(&format!("precision {precision}")),
                "P={precision}: message must name the precision, got {msg:?}"
            ),
            Err(other) => panic!("P={precision}: expected Unsupported, got {other:?}"),
            Ok(_) => panic!("P={precision}: ProgressiveDecoder::new accepted it"),
        }
        if let Some((stderr, status)) = djpeg_stderr_and_status(&data, &format!("p{precision}")) {
            assert!(
                stderr.contains(&format!("Unsupported JPEG data precision {precision}")),
                "P={precision}: djpeg was expected to refuse the precision, stderr {stderr:?}"
            );
            assert_eq!(status, 1, "P={precision}: djpeg exit status");
        } else {
            eprintln!("SKIP: djpeg not found; Rust half of P={precision} still checked");
        }
    }
}

/// libjpeg-turbo 2.x `cjpeg` has no `-precision`; CI provisions 3.x.
fn cjpeg_supports_precision(cjpeg: &std::path::Path) -> bool {
    match Command::new(cjpeg).arg("-help").output() {
        Ok(help) => {
            let text: String = String::from_utf8_lossy(&help.stderr).into_owned()
                + &String::from_utf8_lossy(&help.stdout);
            text.contains("-precision")
        }
        Err(_) => false,
    }
}

/// Issue #716: a 12-bit progressive stream written by stock `cjpeg` is
/// valid, and `djpeg` decodes it. `ProgressiveDecoder` has no 12-bit
/// pipeline: before this fix it returned `Ok` with `precision: 8` and
/// samples from the 8-bit IDCT's range limit (130, 207, 255, … where djpeg's
/// 12-bit samples start at 2). Until P4-293 (#724) adds one, it must refuse.
#[test]
fn issue_716_twelve_bit_progressive_is_refused_not_misdecoded() {
    let cjpeg: std::path::PathBuf = require_c_tool!("cjpeg");
    if !cjpeg_supports_precision(&cjpeg) {
        helpers::skip_missing_c_capability("cjpeg", "-precision");
        return;
    }
    let (width, height): (usize, usize) = (48, 32);
    let ppm: helpers::TempFile = helpers::TempFile::new("issue716_p12.ppm");
    helpers::write_ppm_file(
        ppm.path(),
        width,
        height,
        &helpers::generate_gradient(width, height),
    );
    let jpeg: helpers::TempFile = helpers::TempFile::new("issue716_p12.jpg");
    helpers::run_c_cjpeg(
        &cjpeg,
        &["-precision", "12", "-progressive"],
        ppm.path(),
        jpeg.path(),
    );
    let data: Vec<u8> = std::fs::read(jpeg.path()).expect("read cjpeg output");
    match ProgressiveDecoder::new(&data) {
        Err(JpegError::Unsupported(msg)) => assert!(msg.contains("precision 12"), "{msg:?}"),
        Err(other) => panic!("expected Unsupported, got {other:?}"),
        Ok(_) => panic!("ProgressiveDecoder::new accepted a 12-bit frame"),
    }
    let (stderr, status) =
        djpeg_stderr_and_status(&data, "p12_stock").expect("djpeg ships with cjpeg");
    assert_eq!(
        status, 0,
        "djpeg decodes 12-bit progressive (P4-293 divergence); stderr {stderr:?}"
    );
}

/// Issue #716: the same frame at 8-bit precision. `djpeg` decodes it; the
/// panic in `assemble_4_component` did not depend on the precision at all.
/// Until P4-293 (#724) teaches the 4-component path to upsample, `output()` must
/// report the layout as unsupported rather than index past a plane.
#[test]
fn issue_716_component_sampled_above_luma_is_an_error_not_a_panic() {
    let data: Vec<u8> = with_precision(&with_conforming_sof_length(CRASH_SEED), 8);
    let outcome: Result<(), JpegError> = run_fuzz_sequence(&data);
    assert!(
        matches!(outcome, Err(JpegError::Unsupported(ref msg)) if msg.contains("4-component")),
        "expected the 1x2/1x1/1x1/4x4 layout to be refused, got {outcome:?}"
    );
    if let Some((stderr, status)) = djpeg_stderr_and_status(&data, "p8") {
        // Exit 2 is djpeg's "decoded with warnings" status: the seed has 18
        // stray bytes before its DQT and a corrupt entropy segment.
        assert_eq!(
            status, 2,
            "djpeg decodes this layout (P4-293 divergence); stderr {stderr:?}"
        );
    } else {
        eprintln!("SKIP: djpeg not found; Rust half still checked");
    }
}

// ---------------------------------------------------------------------------
// Sampling sweep: every assemble_* path, every layout, never a panic.
// ---------------------------------------------------------------------------

/// DC coefficient of component `index` in [`minimal_progressive`], and the
/// first two entropy bytes that code it: `10` (category 10) and the ten
/// magnitude bits, then `0` (category 0) for the next block. With a quant
/// step of 1 the IDCT turns DC `d` into the flat sample `128 + d / 8`, so
/// the components decode to 192, 224, 64 and 32.
const DC_LEVELS: [(i32, [u8; 2]); 4] = [
    (512, [0xA0, 0x00]),
    (768, [0xB0, 0x00]),
    (-512, [0x9F, 0xF0]),
    (-768, [0x8F, 0xF0]),
];

/// The flat sample component `index` of [`minimal_progressive`] decodes to.
fn expected_level(index: usize) -> u8 {
    (128 + DC_LEVELS[index].0 / 8) as u8
}

/// A minimal 8-bit progressive stream: SOI, one DQT, SOF2 with the given
/// sampling factors, a DC and an AC Huffman table, then per component a
/// non-interleaved DC-first scan and an AC-first scan (non-interleaved, so
/// no layout exceeds the 10-block MCU limit), EOI. Every block of component
/// `i` has DC `DC_LEVELS[i]` and an EOB, so each component is flat at a
/// level of its own.
///
/// The AC scans matter for the `djpeg` cross-check: with the AC bits still
/// unknown, libjpeg applies interblock smoothing, which reads iMCU-padding
/// blocks as neighbours (P4-296); once every AC bit is known it does not.
fn minimal_progressive(width: u16, height: u16, sampling: &[(u8, u8)]) -> Vec<u8> {
    let mut jpeg: Vec<u8> = vec![0xFF, 0xD8];
    // DQT: table 0, 8-bit entries, all ones.
    jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
    jpeg.extend(std::iter::repeat_n(1u8, 64));
    // SOF2.
    let nc: u8 = sampling.len() as u8;
    let sof_len: u16 = 8 + 3 * nc as u16;
    jpeg.extend_from_slice(&[0xFF, 0xC2]);
    jpeg.extend_from_slice(&sof_len.to_be_bytes());
    jpeg.push(8);
    jpeg.extend_from_slice(&height.to_be_bytes());
    jpeg.extend_from_slice(&width.to_be_bytes());
    jpeg.push(nc);
    for (index, &(h, v)) in sampling.iter().enumerate() {
        jpeg.extend_from_slice(&[index as u8 + 1, (h << 4) | v, 0]);
    }
    // DHT: DC table 0. Code `0` is category 0, code `10` is category 10.
    jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x15, 0x00, 0x01, 0x01]);
    jpeg.extend(std::iter::repeat_n(0u8, 14));
    jpeg.extend_from_slice(&[0x00, 0x0A]);
    // DHT: AC table 0 with a single 1-bit code `0` for EOB (run 0, size 0).
    jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10, 0x01]);
    jpeg.extend(std::iter::repeat_n(0u8, 15));
    jpeg.push(0x00);
    for index in 0..nc {
        // Ss = Se = 0, Ah = Al = 0: a DC-first scan.
        jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, index + 1, 0x00]);
        jpeg.extend_from_slice(&[0x00, 0x00, 0x00]);
        // The first block's DC, then zero bits (category 0) for the rest:
        // 14 bytes code 112 more blocks, more than any layout here needs.
        jpeg.extend_from_slice(&DC_LEVELS[index as usize].1);
        jpeg.extend_from_slice(&[0x00; 14]);
    }
    for index in 0..nc {
        // Ss = 1, Se = 63, Ah = Al = 0: an AC-first scan, one EOB per block.
        jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, index + 1, 0x00]);
        jpeg.extend_from_slice(&[0x01, 0x3F, 0x00]);
        jpeg.extend_from_slice(&[0x00; 16]);
    }
    jpeg.extend_from_slice(&[0xFF, 0xD9]);
    jpeg
}

fn all_factors() -> Vec<(u8, u8)> {
    let mut factors: Vec<(u8, u8)> = Vec::new();
    for h in 1..=4u8 {
        for v in 1..=4u8 {
            factors.push((h, v));
        }
    }
    factors
}

/// Decode `sampling` through `ProgressiveDecoder`, both before any scan and
/// after all of them; return what `output()` returned. The stream is valid,
/// so construction and every scan must succeed: only the assembly may refuse
/// a layout, and an error anywhere else fails the test rather than counting
/// as a refusal. Panics are reported with the layout that caused them.
fn sweep_case(width: u16, height: u16, sampling: &[(u8, u8)]) -> Result<(), JpegError> {
    let data: Vec<u8> = minimal_progressive(width, height, sampling);
    let outcome: std::thread::Result<Result<(), JpegError>> =
        catch_unwind(AssertUnwindSafe(|| -> Result<(), JpegError> {
            let mut progressive: ProgressiveDecoder = ProgressiveDecoder::new(&data)
                .unwrap_or_else(|e: JpegError| panic!("{sampling:?}: new() failed: {e:?}"));
            let before: Result<(), JpegError> = progressive.output().map(|_| ());
            while progressive
                .consume_input()
                .unwrap_or_else(|e: JpegError| panic!("{sampling:?}: a scan failed: {e:?}"))
            {
            }
            let after: Result<libjpeg_turbo_rs::Image, JpegError> = progressive.output();
            assert_eq!(
                before.is_ok(),
                after.is_ok(),
                "output() before and after the scans disagree"
            );
            let image: libjpeg_turbo_rs::Image = after?;
            let bpp: usize = image.pixel_format.bytes_per_pixel();
            assert_eq!(image.width, width as usize);
            assert_eq!(image.height, height as usize);
            assert_eq!(image.data.len(), image.width * image.height * bpp);
            Ok(())
        }));
    outcome.unwrap_or_else(|_| panic!("{width}x{height} sampling {sampling:?} panicked"))
}

/// Issue #716 acceptance: check every `assemble_*` path, not only the
/// four-component one, for a component sampled above another.
#[test]
fn issue_716_no_sampling_layout_panics_in_any_assembly_path() {
    // 37x21 is not an MCU multiple at any factor; 64x32 is at 1, 2 and 4.
    // Before the fix some layouts indexed past a plane at one size and not
    // the other, so both run.
    let sizes: [(u16, u16); 2] = [(37, 21), (64, 32)];
    let factors: Vec<(u8, u8)> = all_factors();
    for &(width, height) in &sizes {
        for &y in &factors {
            if let Err(e) = sweep_case(width, height, &[y]) {
                panic!("grayscale {y:?} must decode, got {e:?}");
            }
            // Three components: which layouts are refused is assemble_ycbcr's
            // existing policy (P4-293, #724), and the fractional ones it
            // accepts are P4-294 (#725). The contract here is no panic, and
            // any refusal is an `Unsupported` from the assembly.
            for &cb in &factors {
                for &cr in &factors {
                    let outcome: Result<(), JpegError> = sweep_case(width, height, &[y, cb, cr]);
                    assert!(
                        matches!(outcome, Ok(()) | Err(JpegError::Unsupported(_))),
                        "3-component {:?}: unexpected {outcome:?}",
                        [y, cb, cr]
                    );
                }
            }
        }
        // Four components: the layout under test is one component out of
        // step with three that share a factor, in each of the four slots.
        for &common in &factors {
            for &odd in &factors {
                for slot in 0..4 {
                    let mut sampling: [(u8, u8); 4] = [common; 4];
                    sampling[slot] = odd;
                    let outcome: Result<(), JpegError> = sweep_case(width, height, &sampling);
                    if odd == common {
                        assert!(
                            outcome.is_ok(),
                            "uniform 4-component {common:?} must decode, got {outcome:?}"
                        );
                    } else {
                        assert!(
                            matches!(
                                outcome,
                                Err(JpegError::Unsupported(ref msg)) if msg.contains("4-component")
                            ),
                            "4-component {sampling:?}: expected the sampling refusal, got {outcome:?}"
                        );
                    }
                }
            }
        }
    }
}

/// Issue #716: a uniformly sampled 4-component frame still assembles, and
/// each output channel comes from its own plane: the four components are
/// flat at four different levels. Cross-checked against `djpeg`, whose PPM
/// writer turns CMYK into RGB with `cmyk_to_rgb` (`cmyk.h`).
#[test]
fn issue_716_uniform_four_component_frame_still_decodes() {
    let (width, height): (usize, usize) = (37, 21);
    let expected: [u8; 4] = [
        expected_level(0),
        expected_level(1),
        expected_level(2),
        expected_level(3),
    ];
    assert_eq!(expected, [192, 224, 64, 32]);
    for sampling in [(1u8, 1u8), (2, 2), (4, 1)] {
        let data: Vec<u8> = minimal_progressive(width as u16, height as u16, &[sampling; 4]);
        let image: libjpeg_turbo_rs::Image = ProgressiveDecoder::new(&data)
            .and_then(|d: ProgressiveDecoder| d.finish())
            .unwrap_or_else(|e: JpegError| panic!("{sampling:?}: {e:?}"));
        assert_eq!(image.pixel_format, PixelFormat::Cmyk);
        assert_eq!((image.width, image.height), (width, height));
        assert_eq!(image.data.len(), width * height * 4);
        for (pixel_index, pixel) in image.data.chunks_exact(4).enumerate() {
            assert_eq!(pixel, expected, "{sampling:?}: pixel {pixel_index}");
        }

        let Some(djpeg) = helpers::djpeg_path() else {
            assert!(!helpers::is_ci(), "CI requires djpeg");
            eprintln!("SKIP: djpeg not found; Rust half of {sampling:?} still checked");
            continue;
        };
        let input: helpers::TempFile =
            helpers::TempFile::new(&format!("issue716_cmyk_{}x{}.jpg", sampling.0, sampling.1));
        input.write_bytes(&data);
        let output: helpers::TempFile =
            helpers::TempFile::new(&format!("issue716_cmyk_{}x{}.ppm", sampling.0, sampling.1));
        let result: std::process::Output = Command::new(&djpeg)
            .arg("-outfile")
            .arg(output.path())
            .arg(input.path())
            .output()
            .expect("run djpeg");
        // Exit 2 is "decoded with warnings": each scan carries more entropy
        // bytes than it needs, which djpeg reports as extraneous.
        let status: i32 = result.status.code().expect("djpeg exited normally");
        assert!(
            status == 0 || status == 2,
            "{sampling:?}: djpeg failed: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let (c_width, c_height, c_rgb): (usize, usize, Vec<u8>) =
            helpers::parse_ppm_file(output.path());
        assert_eq!((c_width, c_height), (width, height), "{sampling:?}");
        // cmyk.h: channel * k / 255 + 0.5, truncated.
        let to_rgb =
            |channel: u8, k: u8| -> u8 { (f64::from(channel) * f64::from(k) / 255.0 + 0.5) as u8 };
        let ours_as_rgb: Vec<u8> = image
            .data
            .chunks_exact(4)
            .flat_map(|p: &[u8]| [to_rgb(p[0], p[3]), to_rgb(p[1], p[3]), to_rgb(p[2], p[3])])
            .collect();
        assert_eq!(ours_as_rgb, c_rgb, "{sampling:?}: differs from djpeg");
    }
}

#[test]
fn fractional_cmyk_requires_upsampling_only_for_packed_output() {
    // P4-294. Raw samples are independent planes. Neither decoder
    // should try to expand them to a common grid under raw_data_out.
    let jpeg = minimal_progressive(37, 21, &[(3, 1), (2, 1), (2, 1), (2, 1)]);
    let packed = Decoder::new(&jpeg).unwrap().decode_image();
    assert!(matches!(packed, Err(JpegError::Unsupported(ref s)) if s.contains("fractional")));
    if let Some((stderr, status)) = djpeg_stderr_and_status(&jpeg, "fractional_cmyk") {
        assert_ne!(status, 0);
        assert!(stderr.to_lowercase().contains("fractional"), "{stderr}");
    }

    let raw = Decoder::new(&jpeg).unwrap().decode_raw().unwrap();
    assert_eq!(raw.planes.len(), 4);
    let Some(oracle) = helpers::c_oracle::raw_decode_c_oracle() else {
        assert!(!helpers::is_ci(), "CI requires the C raw oracle");
        return;
    };
    let expected = helpers::c_oracle::decode_with_raw_c_oracle(&oracle, &jpeg, true).unwrap();
    assert_eq!(expected.len(), 4);
    for (ci, plane) in expected.iter().enumerate() {
        let stride = raw.plane_widths[ci];
        for y in 0..plane.height {
            assert_eq!(
                &raw.planes[ci][y * stride..y * stride + plane.width],
                &plane.samples[y * plane.width..(y + 1) * plane.width],
                "raw component {ci}, row {y}"
            );
        }
    }
}

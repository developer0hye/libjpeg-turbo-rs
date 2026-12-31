//! Issue #357 / P4-58: bounded-input-memory incremental decode from a
//! `Read` source. The interleaved-baseline path must decode from a
//! sliding window without ever buffering the whole compressed stream;
//! progressive and non-interleaved streams fall back to buffering
//! (documented — their entropy layout requires the full stream).

mod helpers;

use libjpeg_turbo_rs::{decompress, decompress_from_reader_incremental, Image};
use std::io::Read;

const BASELINE_420: &[u8] = include_bytes!("fixtures/photo_640x480_420.jpg");
const BASELINE_444: &[u8] = include_bytes!("fixtures/photo_640x480_444.jpg");
const BASELINE_RST: &[u8] = include_bytes!("fixtures/photo_640x480_420_rst.jpg");
const PROGRESSIVE: &[u8] = include_bytes!("fixtures/graphic_640x480_420_prog.jpg");
const GRAY_BASELINE: &[u8] = include_bytes!("fixtures/gray_8x8.jpg");

/// A reader that yields at most `chunk` bytes per read call and counts
/// the total handed out — lets tests drive arbitrarily small feeds.
struct ChunkedReader<'a> {
    data: &'a [u8],
    pos: usize,
    chunk: usize,
}

impl<'a> ChunkedReader<'a> {
    fn new(data: &'a [u8], chunk: usize) -> Self {
        Self {
            data,
            pos: 0,
            chunk,
        }
    }
}

impl Read for ChunkedReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n: usize = buf.len().min(self.chunk).min(self.data.len() - self.pos);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

fn assert_identical(a: &Image, b: &Image, label: &str) {
    assert_eq!(a.width, b.width, "{label}: width");
    assert_eq!(a.height, b.height, "{label}: height");
    assert_eq!(a.pixel_format, b.pixel_format, "{label}: format");
    assert_eq!(a.data, b.data, "{label}: pixels must be byte-identical");
}

/// The incremental path must match the slice path bit-for-bit across
/// chunk sizes that stress every window-boundary case. The slice path
/// is djpeg-pinned by the existing suites, so equality here is
/// transitive C cross-validation.
///
/// A short read makes the driver retry the starved row immediately
/// (it cannot block waiting for a source that may already have
/// delivered the whole image), so a 1-byte drip is retry-per-byte —
/// quadratic in row size by design. The drip cases therefore run on a
/// small interleaved fixture; the 640x480 trio uses realistic chunks.
#[test]
fn incremental_matches_slice_for_baseline_across_chunk_sizes() {
    let small: &[u8] = include_bytes!("fixtures/blue_16x16_420.jpg");
    let small_ref: Image = decompress(small).expect("slice decode small");
    for chunk in [1usize, 3, 7] {
        let streamed: Image = decompress_from_reader_incremental(ChunkedReader::new(small, chunk))
            .unwrap_or_else(|e| panic!("blue_16x16 chunk={chunk}: {e:?}"));
        assert_identical(&small_ref, &streamed, &format!("blue_16x16 chunk={chunk}"));
    }

    for (fixture, name) in [
        (BASELINE_420, "photo_640x480_420"),
        (BASELINE_444, "photo_640x480_444"),
        (BASELINE_RST, "photo_640x480_420_rst"),
    ] {
        let reference: Image = decompress(fixture).expect("slice decode");
        for chunk in [1024usize, 4096, 65536, usize::MAX] {
            let reader = ChunkedReader::new(fixture, chunk);
            let streamed: Image = decompress_from_reader_incremental(reader)
                .unwrap_or_else(|e| panic!("{name} chunk={chunk}: {e:?}"));
            assert_identical(&reference, &streamed, &format!("{name} chunk={chunk}"));
        }
    }
}

/// Progressive input requires the whole entropy stream by construction;
/// the incremental entry point must still decode it correctly (internal
/// buffering fallback), not error.
#[test]
fn incremental_falls_back_correctly_for_progressive() {
    let reference: Image = decompress(PROGRESSIVE).expect("slice decode");
    let streamed: Image = decompress_from_reader_incremental(ChunkedReader::new(PROGRESSIVE, 4096))
        .expect("progressive fallback decode");
    assert_identical(&reference, &streamed, "progressive fallback");

    // Tiny single-MCU baseline gray through a 3-byte drip feed.
    let gray_ref: Image = decompress(GRAY_BASELINE).expect("slice gray");
    let gray_streamed: Image =
        decompress_from_reader_incremental(ChunkedReader::new(GRAY_BASELINE, 3))
            .expect("gray decode");
    assert_identical(&gray_ref, &gray_streamed, "gray");
}

/// Truncated input must surface an error, not hang waiting for bytes
/// or silently return garbage.
#[test]
fn incremental_errors_on_truncated_input() {
    let truncated: &[u8] = &BASELINE_420[..BASELINE_420.len() / 2];
    let result = decompress_from_reader_incremental(ChunkedReader::new(truncated, 4096));
    assert!(result.is_err(), "truncated stream must error, got Ok");

    let result = decompress_from_reader_incremental(ChunkedReader::new(&[], 16));
    assert!(result.is_err(), "empty stream must error");
}

/// I/O errors from the reader must propagate as errors.
#[test]
fn incremental_propagates_reader_errors() {
    struct FailingReader {
        fed: usize,
    }
    impl Read for FailingReader {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if self.fed >= 1024 {
                return Err(std::io::Error::other("simulated network drop"));
            }
            let n: usize = buf.len().min(1024 - self.fed);
            buf[..n].copy_from_slice(&BASELINE_420[self.fed..self.fed + n]);
            self.fed += n;
            Ok(n)
        }
    }
    let result = decompress_from_reader_incremental(FailingReader { fed: 0 });
    assert!(result.is_err(), "reader error must propagate");
}

/// The bounded-memory acceptance criterion (P4-58): the input window a
/// baseline decode holds must stay far below the compressed size. The
/// instrumented entry point reports the peak window; the cap asserted
/// here is the measured value + margin, not a guess — re-measure before
/// tightening.
#[test]
fn incremental_input_window_stays_bounded() {
    // 1.25 MB 1080p baseline: large enough that the fixed refill chunk
    // (64 KiB) is a small fraction of the stream. Measured peak at this
    // 8 KiB feed: 129,203 bytes of allocation capacity (header + entropy
    // window + the 64 KiB read-staging buffer — the metric counts
    // capacities, not just live bytes); a reader delivering 64 KiB or
    // more per call peaks higher, at 195,985. The assertion allows up to
    // 256 KiB — still 4.8x below the compressed size, independent of it.
    let fixture: &[u8] = include_bytes!("fixtures/photo_1920x1080_420.jpg");
    let compressed_len: usize = fixture.len();
    let (image, peak_window): (Image, usize) =
        libjpeg_turbo_rs::decompress_from_reader_incremental_instrumented(ChunkedReader::new(
            fixture, 8192,
        ))
        .expect("instrumented decode");
    let reference: Image = decompress(fixture).expect("slice decode");
    assert_identical(&reference, &image, "instrumented");

    assert!(
        peak_window <= 4 * 64 * 1024,
        "peak input window {peak_window} exceeded 256 KiB"
    );
    assert!(
        peak_window < compressed_len / 4,
        "peak input window {peak_window} must stay well below the \
         compressed size {compressed_len} — the whole point of P4-58"
    );

    // Size-independence across resolutions (the P4-58 acceptance
    // criterion names the 8K fixture): with full-chunk feeds the peak
    // is EXACTLY 195,985 bytes on 1080p (1.25 MB), 4K (5.0 MB), and
    // the 8K corpus fixture alike — measured 2026-07-28.
    for (fixture, label) in [
        (
            &include_bytes!("fixtures/photo_3840x2160_420.jpg")[..],
            "photo_3840x2160_420",
        ),
        (
            &include_bytes!("fixtures/real_world/derived_7680x4320_8k_420_q75.jpg")[..],
            "derived_7680x4320_8k_420_q75",
        ),
    ] {
        let (img, peak): (Image, usize) =
            libjpeg_turbo_rs::decompress_from_reader_incremental_instrumented(ChunkedReader::new(
                fixture,
                usize::MAX,
            ))
            .expect(label);
        let reference: Image = decompress(fixture).expect("slice decode");
        assert_identical(&reference, &img, label);
        assert!(
            peak <= 4 * 64 * 1024,
            "{label}: peak {peak} exceeded 256 KiB on a {} byte stream",
            fixture.len()
        );
    }
}

/// Direct C cross-validation for the 8K acceptance fixture: the
/// incremental output must equal `djpeg`'s PPM byte-for-byte (diff=0),
/// not merely equal our own slice path (codex P2: a shared defect
/// would survive slice-equality alone).
#[test]
fn incremental_8k_matches_djpeg() {
    let djpeg: std::path::PathBuf = require_c_tool!("djpeg");
    let fixture: &[u8] = include_bytes!("fixtures/real_world/derived_7680x4320_8k_420_q75.jpg");

    let img: Image = decompress_from_reader_incremental(ChunkedReader::new(fixture, usize::MAX))
        .expect("incremental 8K decode");

    let dir = tempfile::tempdir().expect("tempdir");
    let src = dir.path().join("8k.jpg");
    std::fs::write(&src, fixture).expect("write fixture");
    let out = std::process::Command::new(&djpeg)
        .arg("-pnm")
        .arg(&src)
        .output()
        .expect("run djpeg");
    assert!(out.status.success(), "djpeg failed on the 8K fixture");
    // P6 header: "P6\n<w> <h>\n255\n" then RGB bytes.
    let header_end: usize = out
        .stdout
        .iter()
        .enumerate()
        .filter(|&(_, b)| *b == b'\n')
        .map(|(i, _)| i)
        .nth(2)
        .expect("PPM header")
        + 1;
    let c_pixels: &[u8] = &out.stdout[header_end..];
    assert_eq!(c_pixels.len(), img.data.len(), "geometry mismatch vs djpeg");
    assert_eq!(
        c_pixels,
        &img.data[..],
        "8K incremental decode must be pixel-identical to djpeg (diff=0)"
    );
}

/// Reviewer P2: the error VARIANT must match `decompress` for header
/// failures — the old code blanket-reported UnexpectedEof where the
/// slice path says "unexpected marker" / "missing SOF".
#[test]
fn incremental_error_variants_match_slice_path() {
    for (input, label) in [
        (&b"\xFF\x65not a jpeg at all"[..], "non-JPEG bytes"),
        (&b"\xFF\xD8\xFF\xD9"[..], "tables-only SOI+EOI"),
    ] {
        let slice_err = decompress(input).expect_err(label);
        let inc_err =
            decompress_from_reader_incremental(ChunkedReader::new(input, 4096)).expect_err(label);
        assert_eq!(
            std::mem::discriminant(&slice_err),
            std::mem::discriminant(&inc_err),
            "{label}: slice={slice_err:?} incremental={inc_err:?}"
        );
    }
}

/// `jpeg` with `stray` in front of each segment up to and including the first SOS.
fn with_stray_bytes_in_the_header(jpeg: &[u8], stray: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = jpeg[..2].to_vec();
    let mut at: usize = 2;
    loop {
        out.extend_from_slice(stray);
        if jpeg[at + 1] == 0xDA {
            break;
        }
        let next: usize = at + 2 + usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
        out.extend_from_slice(&jpeg[at..next]);
        at = next;
    }
    out.extend_from_slice(&jpeg[at..]);
    out
}

/// Bytes between two segments hid the SOS from the reader, which then took the
/// whole stream before it decoded (P4-386).
#[test]
fn incremental_window_stays_bounded_with_stray_bytes_in_the_header() {
    let jpeg: Vec<u8> =
        with_stray_bytes_in_the_header(BASELINE_420, &[0x12, 0xFF, 0x00, 0xFF, 0xD0, 0xFF, 0x01]);
    let expected: Image = decompress(&jpeg).expect("the slice path skips them");
    assert_eq!(expected.data, decompress(BASELINE_420).unwrap().data);
    let peak_of = |jpeg: &[u8], chunk: usize| -> (Image, usize) {
        libjpeg_turbo_rs::decompress_from_reader_incremental_instrumented(ChunkedReader::new(
            jpeg, chunk,
        ))
        .unwrap_or_else(|error| panic!("pieces of {chunk} bytes: {error}"))
    };
    for chunk in [100, 1000, 4096] {
        let (image, peak) = peak_of(&jpeg, chunk);
        assert_identical(&image, &expected, &format!("pieces of {chunk} bytes"));
        assert_eq!(image.warnings, expected.warnings);
        let (_, clean_peak) = peak_of(BASELINE_420, chunk);
        assert!(
            peak <= clean_peak + 4096,
            "pieces of {chunk} bytes: {peak} bytes of input held, {clean_peak} without them"
        );
    }
}

/// The least time of five that the reader takes for a header of `bytes` bytes
/// that arrives in pieces of 256 bytes and never reaches an SOS.
fn endless_header_ms(bytes: usize) -> f64 {
    let mut stream: Vec<u8> = vec![0xFF, 0xD8];
    stream.extend([0xFF, 0xFE, 0x00, 0x02].repeat(bytes / 4));
    (0..5)
        .map(|_| {
            let started = std::time::Instant::now();
            decompress_from_reader_incremental(ChunkedReader::new(&stream, 256))
                .expect_err("a header without an SOS");
            started.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

/// Each piece was read again from the SOI on, so four times the header took
/// sixteen times the time (P4-386).
#[ignore = "timing ratio — runs serially in CI's --test-threads=1 step (P4-152)"]
#[test]
fn header_walk_cost_scales_linearly_with_header_size() {
    let (small, large): (f64, f64) = (endless_header_ms(1 << 19), endless_header_ms(1 << 21));
    let ratio: f64 = large / small;
    eprintln!("512 KiB {small:.2} ms, 2 MiB {large:.2} ms, ratio {ratio:.1}");
    assert!(
        ratio < 8.0,
        "four times the header took {ratio:.1} times the time"
    );
}

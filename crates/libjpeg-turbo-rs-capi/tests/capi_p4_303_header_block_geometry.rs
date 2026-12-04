//! Issue #736 (P4-303): the classic decompressor must publish the frame
//! geometry `jdinput.c` `initial_setup` publishes during `jpeg_read_header`.
//!
//! `libjpeg.txt` ("Raw (downsampled) image data") tells a raw-data caller to size each
//! component's rows from `comp_info[i].width_in_blocks * DCTSIZE` samples and
//! `height_in_blocks * DCTSIZE` rows. Stock sets both at the first SOS
//! (`jdinput.c:119-124`), together with `max_h_samp_factor` /
//! `max_v_samp_factor`, `block_size`, `min_DCT_*_scaled_size`,
//! `total_iMCU_rows`, each component's `DCT_*_scaled_size` and the unaligned
//! `downsampled_width` / `downsampled_height`. The shim left the block counts
//! at 0 and published the downsampled sizes block-aligned, so libtiff's
//! default `JPEGCOLORMODE_RAW` read asked `alloc_sarray` for zero-sample rows,
//! got NULL and failed, and a caller that allocated its own rows got
//! zero-byte rows that `jpeg_read_raw_data` then wrote into.
//!
//! A C oracle (`examples/header_geometry_oracle.c`) prints every one of those
//! fields after `jpeg_read_header`, after `jpeg_calc_output_dimensions` and
//! after `jpeg_start_decompress` on stock libjpeg. The shim runs the same
//! sequence in process and must print the same thing, for 4:2:0, 4:2:2,
//! 4:4:0, 4:1:1, 4:4:4, grayscale and four-component frames at 8 and 12 bits,
//! plus a non-power-of-two sampling, a progressive frame and lossless frames
//! (whose data unit is one sample, not eight). The oracle's `libtiff` mode
//! reads the image the way libtiff does — rows from `cinfo->mem->alloc_sarray`
//! sized from the published fields, `max_v_samp_factor * DCTSIZE` lines a
//! call, no `jpeg_calc_output_dimensions` — and the shim's samples must match
//! stock's byte for byte.
//!
//! Without a stock install the shim half still runs against the values
//! `libjpeg.txt` works through for its own 101x101 4:2:0 example.

use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

mod helpers;

use libjpeg_turbo_rs::{Encoder, PixelFormat, Subsampling};
use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg12_read_raw_data, jpeg_CreateDecompress, jpeg_abort_decompress,
    jpeg_calc_output_dimensions, jpeg_destroy_decompress, jpeg_finish_decompress, jpeg_mem_src,
    jpeg_read_coefficients, jpeg_read_header, jpeg_read_raw_data, jpeg_start_decompress,
    jpeg_std_error, JpegComponentInfoPublic, JpegDecompressPublic, JpegErrorMgr,
};
use libjpeg_turbo_rs_capi::memmgr::{JpegMemoryMgr, JPOOL_IMAGE};

/// `DCTSIZE`.
const DCTSIZE: u32 = 8;
/// `JPEG_HEADER_OK`.
const JPEG_HEADER_OK: c_int = 1;
/// The manual's worked example (`libjpeg.txt`, "Raw (downsampled) image data").
const WIDTH: usize = 101;
const HEIGHT: usize = 101;

/// 12-bit CMYK (Adobe transform 0), 21x13, encoded by stock libjpeg-turbo
/// 3.2.0 (provenance in `capi_p4_267_high_precision_row_bounds.rs`).
static CMYK12: &[u8] = include_bytes!("fixtures/p4_267_cmyk12_21x13.jpg");
/// 16-bit lossless CMYK, 20x10, and 16-bit lossless RGB, 24x16 (same
/// provenance).
static CMYK16_LOSSLESS: &[u8] = include_bytes!("fixtures/p4_267_cmyk16_lossless_20x10.jpg");
static RGB16_LOSSLESS: &[u8] = include_bytes!("fixtures/p4_267_rgb16_lossless_24x16.jpg");

/// One decode sequence. Every one starts with `jpeg_read_header`; the names
/// are the oracle's `mode` argument.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    /// `raw_data_out = TRUE`, `jpeg_calc_output_dimensions`, start.
    Raw,
    /// `raw_data_out = TRUE`, start, with no `jpeg_calc_output_dimensions`.
    RawNoCalc,
    /// Scanline output: `jpeg_calc_output_dimensions`, start.
    Scan,
    /// Scanline output: start, with no `jpeg_calc_output_dimensions`.
    ScanNoCalc,
    /// `RawNoCalc` followed by libtiff's raw read.
    Libtiff,
    /// `jpeg_read_coefficients` straight after the header, as jpegtran does.
    Coefs,
}

impl Mode {
    fn arg(self) -> &'static str {
        match self {
            Mode::Raw => "raw",
            Mode::RawNoCalc => "rawnocalc",
            Mode::Scan => "scan",
            Mode::ScanNoCalc => "scannocalc",
            Mode::Libtiff => "libtiff",
            Mode::Coefs => "coefs",
        }
    }
}

thread_local! {
    /// The `msg_code` of the first `error_exit` since the run began.
    static RAISED: Cell<Option<c_int>> = const { Cell::new(None) };
}

/// Records the first failure's code. The shim returns after `error_exit`
/// rather than requiring a `longjmp`, so the entry point that raised must
/// itself stop and return its failure value.
unsafe extern "C" fn recording_error_exit(cinfo: *mut c_void) {
    // SAFETY: the error path reads only the leading `err` pointer and the
    // error manager's `msg_code`.
    let code: c_int = unsafe {
        let err: *mut JpegErrorMgr = (cinfo as *const *mut JpegErrorMgr).read();
        std::ptr::addr_of!((*err).msg_code).read()
    };
    RAISED.with(|raised| {
        if raised.get().is_none() {
            raised.set(Some(code));
        }
    });
}

/// What one run reports: the geometry text (the oracle's `GEOM` / `COMP` /
/// `LIBTIFF` lines) and, in libtiff mode, each component's delivered samples
/// inside its block-aligned extent.
#[derive(Debug, PartialEq)]
struct Report {
    text: String,
    planes: Vec<Vec<i32>>,
}

/// The oracle's `GEOM` block for one step, read from the shim's decompressor.
///
/// # Safety
/// `c` points at a live decompressor whose `comp_info` holds
/// `num_components` entries.
unsafe fn geometry_block(step: &str, c: *const JpegDecompressPublic) -> String {
    let d: &JpegDecompressPublic = &*c;
    let mut text: String = format!(
        "GEOM {step} {} {} {} {} {} {} {} {}\n",
        d.data_precision,
        d.num_components,
        d.max_h_samp_factor,
        d.max_v_samp_factor,
        d.block_size,
        d.min_DCT_h_scaled_size,
        d.min_DCT_v_scaled_size,
        d.total_iMCU_rows
    );
    let comps: &[JpegComponentInfoPublic] =
        std::slice::from_raw_parts(d.comp_info, d.num_components as usize);
    for (ci, comp) in comps.iter().enumerate() {
        text.push_str(&format!(
            "COMP {ci} {} {} {} {} {} {} {} {}\n",
            comp.h_samp_factor,
            comp.v_samp_factor,
            comp.width_in_blocks,
            comp.height_in_blocks,
            comp.downsampled_width,
            comp.downsampled_height,
            comp.dct_h_scaled_size,
            comp.dct_v_scaled_size
        ));
    }
    text
}

/// Run `mode` on `jpeg` through the shim, the way the oracle drives stock.
fn run_shim(jpeg: &[u8], mode: Mode) -> Report {
    let mut err: JpegErrorMgr = unsafe { std::mem::zeroed() };
    let mut cinfo: JpegDecompressPublic = unsafe { std::mem::zeroed() };
    cinfo.err = unsafe { jpeg_std_error(&mut err) };
    RAISED.with(|raised| raised.set(None));
    // SAFETY: `cinfo.err` is the error manager `jpeg_std_error` just filled.
    unsafe { (*cinfo.err).error_exit = Some(recording_error_exit) };
    // Every later access goes through this pointer: the entry points mutate
    // the struct behind it, so reading `cinfo` by place would assume it
    // unchanged.
    let c: *mut JpegDecompressPublic = &mut cinfo;
    let cinfo_ptr: *mut c_void = c.cast();
    let mut text: String = String::new();
    unsafe {
        jpeg_CreateDecompress(cinfo_ptr, 80, std::mem::size_of::<JpegDecompressPublic>());
        jpeg_mem_src(
            cinfo_ptr,
            jpeg.as_ptr(),
            jpeg.len() as std::os::raw::c_ulong,
        );
        assert_eq!(jpeg_read_header(cinfo_ptr, 1), JPEG_HEADER_OK);
        text.push_str(&geometry_block("header", c));
        if mode == Mode::Coefs {
            let coefs: *mut c_void = jpeg_read_coefficients(cinfo_ptr);
            text.push_str(&match RAISED.with(|raised| raised.take()) {
                Some(code) => format!("COEFS ERROR {code}\n"),
                None if coefs.is_null() => "COEFS NULL\n".to_string(),
                None => "COEFS OK\n".to_string(),
            });
            jpeg_destroy_decompress(cinfo_ptr);
            return Report {
                text,
                planes: Vec::new(),
            };
        }
        if !matches!(mode, Mode::Scan | Mode::ScanNoCalc) {
            (*c).raw_data_out = 1;
        }
        if matches!(mode, Mode::Raw | Mode::Scan) {
            jpeg_calc_output_dimensions(cinfo_ptr);
            text.push_str(&geometry_block("calc", c));
        }
        assert_eq!(jpeg_start_decompress(cinfo_ptr), 1, "{mode:?}: start");
        text.push_str(&geometry_block("start", c));
    }
    let planes: Vec<Vec<i32>> = if mode == Mode::Libtiff {
        // SAFETY: `c` is the started decompressor above.
        unsafe { libtiff_read(c, &mut text) }
    } else {
        unsafe { jpeg_abort_decompress(cinfo_ptr) };
        Vec::new()
    };
    unsafe { jpeg_destroy_decompress(cinfo_ptr) };
    assert_eq!(
        RAISED.with(|raised| raised.get()),
        None,
        "{mode:?}: the decode raised an error"
    );
    Report { text, planes }
}

/// libtiff's raw read (`tif_jpeg.c` `alloc_downsampled_buffers` and
/// `JPEGDecodeRaw`): every size comes from the published fields, nothing is
/// recomputed. Returns each component's samples inside the block-aligned
/// extent and appends the oracle's `LIBTIFF` line to `text`.
///
/// # Safety
/// `c` is a decompressor started with `raw_data_out = TRUE`.
unsafe fn libtiff_read(c: *mut JpegDecompressPublic, text: &mut String) -> Vec<Vec<i32>> {
    let cinfo_ptr: *mut c_void = c.cast();
    let precision: c_int = (*c).data_precision;
    let lines_per_call: u32 = (*c).max_v_samp_factor as u32 * DCTSIZE;
    // Zero lines a call would spin the read loop instead of failing.
    assert!(
        lines_per_call > 0,
        "published max_v_samp_factor {} after jpeg_start_decompress",
        (*c).max_v_samp_factor
    );
    let num_components: usize = (*c).num_components as usize;
    let mem: *const JpegMemoryMgr = (*c).mem.cast();
    let alloc_sarray = (*mem).alloc_sarray.expect("alloc_sarray in the vtable");
    // `(row_samples, plane_rows, rows_per_call, rows)` per component.
    let mut layouts: Vec<(u32, u32, u32, *mut *mut u8)> = Vec::with_capacity(num_components);
    for ci in 0..num_components {
        let comp: &JpegComponentInfoPublic = &*(*c).comp_info.add(ci);
        let row_samples: u32 = comp.width_in_blocks * DCTSIZE;
        let rows_per_call: u32 = comp.v_samp_factor as u32 * DCTSIZE;
        let plane_rows: u32 = comp.height_in_blocks * DCTSIZE;
        let rows: *mut *mut u8 = alloc_sarray(cinfo_ptr, JPOOL_IMAGE, row_samples, rows_per_call);
        assert!(
            !rows.is_null(),
            "alloc_sarray({row_samples}, {rows_per_call}) returned NULL for component {ci}: \
             libtiff fails JPEGPreDecode here (P4-303, #736)"
        );
        layouts.push((row_samples, plane_rows, rows_per_call, rows));
    }
    let mut planes: Vec<Vec<i32>> = layouts
        .iter()
        .map(|(row_samples, plane_rows, _, _)| vec![0; (*row_samples * *plane_rows) as usize])
        .collect();
    let mut image: Vec<*mut *mut u8> = layouts.iter().map(|layout| layout.3).collect();
    let mut calls: u32 = 0;
    // `jpeg_read_raw_data` advances `output_scanline` through `cinfo_ptr`, a
    // mutation clippy cannot see through the raw pointer, so this is a
    // `loop` with an explicit exit rather than a `while` on the fields.
    loop {
        let scanline_before: u32 = (*c).output_scanline;
        if scanline_before >= (*c).output_height {
            break;
        }
        let got: u32 = if precision == 8 {
            jpeg_read_raw_data(cinfo_ptr, image.as_mut_ptr(), lines_per_call)
        } else {
            jpeg12_read_raw_data(cinfo_ptr, image.as_mut_ptr().cast(), lines_per_call)
        };
        assert_eq!(got, lines_per_call, "read {calls}: lines returned");
        assert!(
            (*c).output_scanline > scanline_before,
            "read {calls}: output_scanline stayed at {scanline_before}"
        );
        for (ci, (row_samples, plane_rows, rows_per_call, rows)) in layouts.iter().enumerate() {
            let first: u32 = calls * rows_per_call;
            for row in 0..*rows_per_call {
                if first + row >= *plane_rows {
                    break;
                }
                let destination: usize = ((first + row) * row_samples) as usize;
                let source: *mut u8 = *rows.add(row as usize);
                for col in 0..*row_samples as usize {
                    planes[ci][destination + col] = if precision == 8 {
                        i32::from(*source.add(col))
                    } else {
                        i32::from(*source.cast::<i16>().add(col))
                    };
                }
            }
        }
        calls += 1;
    }
    let finished: u8 = jpeg_finish_decompress(cinfo_ptr) as u8;
    text.push_str(&format!("LIBTIFF {lines_per_call} {calls} {finished}\n"));
    planes
}

/// Parse the oracle's stdout: the text lines, then in libtiff mode the
/// binary planes sized from its own last `COMP` lines.
fn parse_oracle(stdout: &[u8], mode: Mode) -> Report {
    let mut text: String = String::new();
    let mut rest: &[u8] = stdout;
    let mut extents: Vec<usize> = Vec::new();
    let mut precision: i64 = 8;
    while let Some(newline) = rest.iter().position(|&byte| byte == b'\n') {
        let line: String = String::from_utf8(rest[..newline].to_vec()).expect("oracle text line");
        rest = &rest[newline + 1..];
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields.first().copied() {
            Some("GEOM") => {
                precision = fields[2].parse().expect("precision");
                extents.clear();
            }
            Some("COMP") => {
                let wib: usize = fields[4].parse().expect("width_in_blocks");
                let hib: usize = fields[5].parse().expect("height_in_blocks");
                extents.push(wib * DCTSIZE as usize * hib * DCTSIZE as usize);
            }
            _ => {}
        }
        text.push_str(&line);
        text.push('\n');
        if line.starts_with("LIBTIFF") {
            break;
        }
    }
    let mut planes: Vec<Vec<i32>> = Vec::new();
    if mode == Mode::Libtiff {
        let bytes_per_sample: usize = if precision == 8 { 1 } else { 2 };
        for count in extents {
            assert!(
                rest.len() >= count * bytes_per_sample,
                "oracle wrote a short plane"
            );
            planes.push(
                rest[..count * bytes_per_sample]
                    .chunks_exact(bytes_per_sample)
                    .map(|chunk| match chunk {
                        [byte] => i32::from(*byte),
                        [low, high] => i32::from(i16::from_le_bytes([*low, *high])),
                        _ => unreachable!("one or two bytes per sample"),
                    })
                    .collect(),
            );
            rest = &rest[count * bytes_per_sample..];
        }
    }
    assert!(rest.is_empty(), "oracle wrote trailing bytes");
    Report { text, planes }
}

/// The oracle, built once per process: `build_classic_oracle` compiles into
/// one path per process and oracle, so tests building it concurrently would
/// run each other's half-written binary.
fn oracle() -> Option<PathBuf> {
    static ORACLE: OnceLock<Option<PathBuf>> = OnceLock::new();
    let oracle: Option<PathBuf> = ORACLE
        .get_or_init(|| helpers::build_classic_oracle("header_geometry_oracle"))
        .clone();
    if oracle.is_none() {
        eprintln!(
            "SKIP (C half only): no classic libjpeg development install found; set \
             LIBJPEG_TURBO_PREFIX to make this a hard failure."
        );
    }
    oracle
}

/// The oracle's exit status for "this libjpeg predates libjpeg-turbo 3.0 and
/// cannot run the case": it refused a 12-bit or lossless header, or has no
/// 12-bit API for a 12-bit libtiff read.
const ORACLE_NO_12BIT_API: i32 = 3;

/// Whether `jpeg`'s frame is one only libjpeg-turbo 3.0 and later reads: a
/// lossless SOF, or a precision other than 8. Only those cases may take the
/// oracle's "predates 3.0" exit; an 8-bit lossy header that a 2.x libjpeg
/// refuses is a failure, not a skip.
fn needs_libjpeg_turbo_3(jpeg: &[u8]) -> bool {
    let mut at: usize = 2;
    while at + 4 <= jpeg.len() && jpeg[at] == 0xFF {
        let marker: u8 = jpeg[at + 1];
        let length: usize = (usize::from(jpeg[at + 2]) << 8) | usize::from(jpeg[at + 3]);
        let is_sof: bool = (0xC0..=0xCF).contains(&marker) && ![0xC4, 0xC8, 0xCC].contains(&marker);
        if is_sof {
            let is_lossless: bool = [0xC3, 0xC7, 0xCB, 0xCF].contains(&marker);
            return is_lossless || jpeg.get(at + 4).is_some_and(|&precision| precision != 8);
        }
        at += 2 + length;
    }
    panic!("no SOF marker found in the test input");
}

/// Run `mode` on `jpeg` through stock libjpeg, or `None` where no stock
/// development install exists (refused under `LIBJPEG_TURBO_PREFIX`).
fn run_stock(oracle: Option<&Path>, jpeg: &[u8], mode: Mode) -> Option<Report> {
    let oracle: &Path = oracle?;
    let dir = tempfile::tempdir().expect("tempdir for the oracle input");
    let input: PathBuf = dir.path().join("geometry_input.jpg");
    std::fs::write(&input, jpeg).expect("write the oracle input");
    let output = Command::new(oracle)
        .arg(&input)
        .arg(mode.arg())
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", oracle.display()));
    if output.status.code() == Some(ORACLE_NO_12BIT_API)
        && needs_libjpeg_turbo_3(jpeg)
        && !helpers::oracle_is_required()
    {
        eprintln!(
            "SKIP (C half of a 12-bit or lossless case): the stock libjpeg found predates \
             libjpeg-turbo 3.0; set LIBJPEG_TURBO_PREFIX to a 3.x install to make this a hard \
             failure."
        );
        return None;
    }
    assert!(
        output.status.success(),
        "header_geometry_oracle exited {:?}:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    Some(parse_oracle(&output.stdout, mode))
}

/// A 101x101 frame with structure in both directions.
fn rgb_frame() -> Vec<u8> {
    (0..HEIGHT)
        .flat_map(|y| {
            (0..WIDTH).flat_map(move |x| {
                [
                    (x * 2 + y) as u8,
                    ((y * 3) ^ (x * 5)) as u8,
                    (x * y / 37) as u8,
                ]
            })
        })
        .collect()
}

/// A four-channel frame for the CMYK encodes.
fn cmyk_frame() -> Vec<u8> {
    rgb_frame()
        .chunks_exact(3)
        .flat_map(|px| [px[0], px[1], px[2], px[0] ^ px[1]])
        .collect()
}

fn encode_8bit(subsampling: Subsampling) -> Vec<u8> {
    libjpeg_turbo_rs::compress(
        &rgb_frame(),
        WIDTH,
        HEIGHT,
        PixelFormat::Rgb,
        90,
        subsampling,
    )
    .unwrap_or_else(|e| panic!("encode 101x101 {subsampling:?}: {e}"))
}

fn encode_with(pixels: &[u8], format: PixelFormat, factors: Option<Vec<(u8, u8)>>) -> Vec<u8> {
    let mut encoder: Encoder<'_> = Encoder::new(pixels, WIDTH, HEIGHT, format).quality(90);
    if let Some(factors) = factors {
        encoder = encoder.sampling_factors(factors);
    }
    encoder
        .encode()
        .unwrap_or_else(|e| panic!("encode 101x101 {format:?}: {e}"))
}

fn encode_12bit(components: usize, subsampling: Subsampling) -> Vec<u8> {
    let frame: Vec<u8> = match components {
        1 => rgb_frame().chunks_exact(3).map(|px| px[1]).collect(),
        3 => rgb_frame(),
        _ => unreachable!("the 12-bit encoder takes 1 or 3 components"),
    };
    let samples: Vec<i16> = frame.iter().map(|&s| i16::from(s) * 16).collect();
    libjpeg_turbo_rs::compress_12bit(&samples, WIDTH, HEIGHT, components, 90, subsampling)
        .unwrap_or_else(|e| panic!("encode 12-bit 101x101 {components}c {subsampling:?}: {e}"))
}

/// The lossy fixtures: every sampling geometry the issue names, at 8 bits.
fn lossy_8bit_cases() -> Vec<(&'static str, Vec<u8>)> {
    let luma: Vec<u8> = rgb_frame().chunks_exact(3).map(|px| px[1]).collect();
    vec![
        ("8-bit 4:2:0", encode_8bit(Subsampling::S420)),
        ("8-bit 4:2:2", encode_8bit(Subsampling::S422)),
        ("8-bit 4:4:0", encode_8bit(Subsampling::S440)),
        ("8-bit 4:1:1", encode_8bit(Subsampling::S411)),
        ("8-bit 4:4:4", encode_8bit(Subsampling::S444)),
        (
            "8-bit grayscale",
            encode_with(&luma, PixelFormat::Grayscale, None),
        ),
        (
            "8-bit CMYK 4:4:4",
            encode_with(&cmyk_frame(), PixelFormat::Cmyk, None),
        ),
        (
            "8-bit four-component 2x2/1x1/1x1/2x2",
            encode_with(
                &cmyk_frame(),
                PixelFormat::Cmyk,
                Some(vec![(2, 2), (1, 1), (1, 1), (2, 2)]),
            ),
        ),
        // Not a power of two: `ceil(101 / 3)` is 34 chroma samples where a
        // block-aligned value would be 40.
        (
            "8-bit 3x2/1x1/1x1",
            encode_with(
                &rgb_frame(),
                PixelFormat::Rgb,
                Some(vec![(3, 2), (1, 1), (1, 1)]),
            ),
        ),
        (
            "8-bit progressive 4:2:0",
            Encoder::new(&rgb_frame(), WIDTH, HEIGHT, PixelFormat::Rgb)
                .quality(90)
                .subsampling(Subsampling::S420)
                .progressive(true)
                .encode()
                .unwrap_or_else(|e| panic!("encode progressive 101x101: {e}")),
        ),
    ]
}

/// The same geometries at 12 bits.
fn lossy_12bit_cases() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("12-bit 4:2:0", encode_12bit(3, Subsampling::S420)),
        ("12-bit 4:2:2", encode_12bit(3, Subsampling::S422)),
        ("12-bit 4:4:0", encode_12bit(3, Subsampling::S440)),
        ("12-bit 4:1:1", encode_12bit(3, Subsampling::S411)),
        ("12-bit 4:4:4", encode_12bit(3, Subsampling::S444)),
        ("12-bit grayscale", encode_12bit(1, Subsampling::S444)),
        // The 12-bit encoder takes one or three components, so the
        // four-component row is the CMYK fixture P4-267 committed: 21x13,
        // not block-aligned either way.
        ("12-bit CMYK 21x13", CMYK12.to_vec()),
    ]
}

/// Compare one case's shim report with stock's. Without an oracle the shim
/// report is returned unchecked, for the caller's own assertions.
fn check_against_stock(label: &str, jpeg: &[u8], mode: Mode, oracle: Option<&Path>) -> Report {
    let ours: Report = run_shim(jpeg, mode);
    if let Some(stock) = run_stock(oracle, jpeg, mode) {
        assert_eq!(
            ours.text,
            stock.text,
            "{label} ({}): published geometry differs from stock libjpeg (P4-303, #736)",
            mode.arg()
        );
        assert_eq!(
            ours.planes.len(),
            stock.planes.len(),
            "{label}: libtiff-read components"
        );
        for (ci, (mine, theirs)) in ours.planes.iter().zip(&stock.planes).enumerate() {
            let mismatches: usize = mine.iter().zip(theirs).filter(|(a, b)| a != b).count();
            assert_eq!(
                (mine.len(), mismatches),
                (theirs.len(), 0),
                "{label}: component {ci}: libtiff-read samples differ from stock libjpeg's"
            );
        }
    }
    ours
}

/// Issue #736 (P4-303): the manual's own example, checked without an oracle
/// too. `libjpeg.txt` works it through: Y is 13 blocks (104 samples) each
/// way, chroma 7; the unaligned sizes are `ceil(101 * h / max_h)`.
#[test]
fn header_publishes_the_manuals_4_2_0_example() {
    let oracle: Option<PathBuf> = oracle();
    let report: Report = check_against_stock(
        "8-bit 4:2:0",
        &encode_8bit(Subsampling::S420),
        Mode::Raw,
        oracle.as_deref(),
    );
    let expected_block: String = "8 3 2 2 8 8 8 7\n\
         COMP 0 2 2 13 13 101 101 8 8\n\
         COMP 1 1 1 7 7 51 51 8 8\n\
         COMP 2 1 1 7 7 51 51 8 8\n"
        .to_string();
    let expected: String = ["header", "calc", "start"]
        .iter()
        .map(|step| format!("GEOM {step} {expected_block}"))
        .collect();
    assert_eq!(report.text, expected, "P4-303 (#736): 101x101 4:2:0");
}

/// Issue #736 (P4-303): every 8-bit geometry, through each sequence, equals
/// stock at every step. The two sequences without `jpeg_calc_output_dimensions`
/// are P4-162's: the 8-bit `jpeg_start_decompress` runs it only on its
/// buffered-image path, so what a caller reads after start is what
/// `jpeg_read_header` published.
#[test]
fn header_geometry_matches_stock_8bit() {
    let oracle: Option<PathBuf> = oracle();
    for (label, jpeg) in lossy_8bit_cases() {
        for mode in [Mode::Raw, Mode::RawNoCalc, Mode::Scan, Mode::ScanNoCalc] {
            check_against_stock(label, &jpeg, mode, oracle.as_deref());
        }
    }
}

/// Issue #736 (P4-303): the 12-bit twins.
#[test]
fn header_geometry_matches_stock_12bit() {
    let oracle: Option<PathBuf> = oracle();
    for (label, jpeg) in lossy_12bit_cases() {
        for mode in [Mode::Raw, Mode::RawNoCalc, Mode::Scan, Mode::ScanNoCalc] {
            check_against_stock(label, &jpeg, mode, oracle.as_deref());
        }
    }
}

/// Issue #736 (P4-303): a lossless frame's data unit is one sample, so its
/// block counts are sample counts and its DCT sizes are 1 (`jdinput.c`
/// `initial_setup`'s `data_unit`), before and after master selection.
#[test]
fn header_geometry_matches_stock_lossless() {
    let oracle: Option<PathBuf> = oracle();
    let luma: Vec<u8> = rgb_frame().chunks_exact(3).map(|px| px[1]).collect();
    let cases: [(&str, Vec<u8>); 2] = [
        (
            "8-bit lossless grayscale",
            libjpeg_turbo_rs::compress_lossless(&luma, WIDTH, HEIGHT, PixelFormat::Grayscale)
                .unwrap_or_else(|e| panic!("encode lossless grayscale: {e}")),
        ),
        (
            "8-bit lossless RGB",
            libjpeg_turbo_rs::compress_lossless_extended(
                &rgb_frame(),
                WIDTH,
                HEIGHT,
                PixelFormat::Rgb,
                1,
                0,
            )
            .unwrap_or_else(|e| panic!("encode lossless RGB: {e}")),
        ),
    ];
    for ((label, jpeg), components) in cases.iter().zip([1usize, 3]) {
        check_against_stock(label, jpeg, Mode::ScanNoCalc, oracle.as_deref());
        let report: Report = check_against_stock(label, jpeg, Mode::Scan, oracle.as_deref());
        // The block count is the sample count and every DCT size is 1, at
        // each of the three steps: no `* 8` anywhere.
        let comp_lines: Vec<&str> = report
            .text
            .lines()
            .filter(|line| line.starts_with("COMP "))
            .collect();
        assert_eq!(
            comp_lines.len(),
            3 * components,
            "{label}: one COMP line per component per step\n{}",
            report.text
        );
        for line in &comp_lines {
            assert!(
                line.ends_with(" 1 1 101 101 101 101 1 1"),
                "{label}: lossless component geometry `{line}`\n{}",
                report.text
            );
        }
        for line in report.text.lines().filter(|line| line.starts_with("GEOM ")) {
            let fields: Vec<&str> = line.split(' ').collect();
            assert_eq!(
                fields[5..9],
                ["1", "1", "1", "1"],
                "{label}: max_v, block_size and min_DCT sizes in `{line}`"
            );
        }
    }
    // 16-bit lossless decodes through the high-precision start, which runs
    // `jpeg_calc_output_dimensions` itself.
    for (label, jpeg) in [
        ("16-bit lossless CMYK 20x10", CMYK16_LOSSLESS),
        ("16-bit lossless RGB 24x16", RGB16_LOSSLESS),
    ] {
        check_against_stock(label, jpeg, Mode::Scan, oracle.as_deref());
        check_against_stock(label, jpeg, Mode::ScanNoCalc, oracle.as_deref());
    }
}

/// Issue #736 (P4-303): libtiff's `JPEGCOLORMODE_RAW` read. Rows come from
/// `alloc_sarray(width_in_blocks * DCTSIZE, v_samp_factor * DCTSIZE)` and
/// each call asks for `max_v_samp_factor * DCTSIZE` lines, all read after
/// `jpeg_start_decompress` with no `jpeg_calc_output_dimensions`; the shim
/// must deliver stock's samples and finish.
#[test]
fn libtiff_shaped_raw_read_matches_stock() {
    let oracle: Option<PathBuf> = oracle();
    let mut cases: Vec<(&'static str, Vec<u8>)> = lossy_8bit_cases();
    cases.push(("12-bit 4:2:0", encode_12bit(3, Subsampling::S420)));
    cases.push(("12-bit 4:2:2", encode_12bit(3, Subsampling::S422)));
    for (label, jpeg) in &cases {
        let report: Report = check_against_stock(label, jpeg, Mode::Libtiff, oracle.as_deref());
        let tail: &str = report
            .text
            .lines()
            .last()
            .expect("a LIBTIFF line")
            .trim_start_matches("LIBTIFF ");
        assert!(
            tail.ends_with(" 1"),
            "{label}: jpeg_finish_decompress after the libtiff read returned FALSE ({tail})"
        );
    }
}

/// Issue #736 (P4-303): `jpegtran` reads coefficients straight after the
/// header. Stock refuses a lossless frame there with `JERR_NOTIMPL`
/// (`jdtrans.c:51-52`); the shim returned NULL without `error_exit`, and
/// transupp dereferenced it. Publishing the geometry at `jpeg_read_header`
/// let `jpegtran -perfect` reach that path, where the zero MCU dimensions had
/// stopped it before, so the refusal lands with this fix.
#[test]
fn read_coefficients_refuses_a_lossless_frame_like_stock() {
    /// `JERR_NOTIMPL` in the v8 message table.
    const JERR_NOTIMPL: c_int = 48;
    let oracle: Option<PathBuf> = oracle();
    let luma: Vec<u8> = rgb_frame().chunks_exact(3).map(|px| px[1]).collect();
    let lossless: [(&str, Vec<u8>); 3] = [
        (
            "8-bit lossless grayscale",
            libjpeg_turbo_rs::compress_lossless(&luma, WIDTH, HEIGHT, PixelFormat::Grayscale)
                .unwrap_or_else(|e| panic!("encode lossless grayscale: {e}")),
        ),
        ("16-bit lossless CMYK 20x10", CMYK16_LOSSLESS.to_vec()),
        ("16-bit lossless RGB 24x16", RGB16_LOSSLESS.to_vec()),
    ];
    for (label, jpeg) in &lossless {
        let report: Report = check_against_stock(label, jpeg, Mode::Coefs, oracle.as_deref());
        assert!(
            report
                .text
                .ends_with(&format!("COEFS ERROR {JERR_NOTIMPL}\n")),
            "{label}: jpeg_read_coefficients on a lossless frame\n{}",
            report.text
        );
    }
    // A lossy frame still reads.
    let report: Report = check_against_stock(
        "8-bit 4:2:0",
        &encode_8bit(Subsampling::S420),
        Mode::Coefs,
        oracle.as_deref(),
    );
    assert!(
        report.text.ends_with("COEFS OK\n"),
        "8-bit 4:2:0: jpeg_read_coefficients\n{}",
        report.text
    );
}

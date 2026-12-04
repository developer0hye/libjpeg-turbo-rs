//! Issue #615 (P4-195): `jpeg_read_raw_data` / `jpeg12_read_raw_data` must
//! write no more of a caller's buffer than `libjpeg.txt` tells it to
//! allocate.
//!
//! The manual ("Raw data" section) sizes each component row to
//! `width_in_blocks * DCTSIZE` samples and says entirely dummy DCT blocks
//! "are not processed so you need not allocate space for them" — and works
//! the 101x101 4:2:0 example: 104 Y columns and rows. Upstream enforces it:
//! `jdcoefct.c` bounds its columns by `last_MCU_col[ci]` (from
//! `width_in_blocks`) and the rows of the last iMCU row by `height_in_blocks`.
//! The shim copied its MCU-aligned plane extent instead — 112 Y samples into
//! each 104-sample row, and the dummy Y rows 104..111 of the last call.
//!
//! Each case hands the entry point rows of exactly the documented width in
//! one slab per component, each row followed by a guard strip, and refills
//! the slab with a position-dependent canary before every call: the guard
//! strips and the rows of dummy block rows must still hold it afterwards.
//! The slab keeps the pre-fix overrun inside memory the test owns, so the
//! regression fails by assertion rather than by corrupting the heap. Every
//! sample inside the extent must also equal the native decode the entry point
//! copies from, so an under-copy fails even where the oracle cannot run.
//!
//! A C oracle (`examples/raw_data_extent_oracle.c`) runs the same procedure
//! on stock libjpeg. It makes the contract a measurement — stock leaves the
//! guards and dummy rows untouched — and supplies the reference for every
//! sample inside the block-aligned extent, which must match byte for byte.
//! The 12-bit cases need libjpeg-turbo 3.0 or later for that half.
//!
//! The rows are sized from the `comp_info[].width_in_blocks` /
//! `height_in_blocks` and `max_v_samp_factor` the shim publishes, read after
//! `jpeg_start_decompress` with no `jpeg_calc_output_dimensions` call, the
//! way the manual's caller and libtiff read them (P4-303, #736); where the
//! oracle runs, they are checked against the values stock publishes.

use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

mod helpers;

use libjpeg_turbo_rs::{PixelFormat, Subsampling};
use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg12_read_raw_data, jpeg_CreateDecompress, jpeg_destroy_decompress, jpeg_finish_decompress,
    jpeg_mem_src, jpeg_read_header, jpeg_read_raw_data, jpeg_start_decompress, jpeg_std_error,
    JpegComponentInfoPublic, JpegDecompressPublic, JpegErrorMgr,
};

/// `DCTSIZE`: the shim's raw path decodes unscaled 8x8 blocks.
const DCTSIZE: usize = 8;
/// Samples past the documented row end that must stay untouched. Larger
/// than the widest pre-fix overrun (`(max_h - 1) * 8` = 24 at 4:1:1), so the
/// red run writes only into memory the test owns.
const GUARD: usize = 32;
/// `JPEG_HEADER_OK`.
const JPEG_HEADER_OK: c_int = 1;

/// The manual's worked example (`libjpeg.txt`, "Raw data" section).
const WIDTH: usize = 101;
const HEIGHT: usize = 101;

/// A sample type one of the two raw-data entry points delivers.
trait RawSample: Copy + PartialEq + std::fmt::Debug {
    const PRECISION: c_int;
    /// The canary at one slab position; must equal the C oracle's.
    fn canary(component: usize, row: usize, col: usize) -> Self;
    fn to_i32(self) -> i32;
    /// # Safety
    /// `cinfo` is a started decompressor; `image` satisfies the
    /// `JSAMPIMAGE` contract for one iMCU row.
    unsafe fn read_raw(cinfo: *mut c_void, image: *mut *mut *mut Self, max_lines: u32) -> u32;
    /// The native raw decode the entry point copies from, as
    /// `(planes, plane_widths)` with MCU-aligned row strides.
    fn native_planes(jpeg: &[u8]) -> (Vec<Vec<i32>>, Vec<usize>);
}

/// `canary8` in the oracle.
fn canary_seed(component: usize, row: usize, col: usize) -> u32 {
    (row as u32)
        .wrapping_mul(31)
        .wrapping_add((col as u32).wrapping_mul(7))
        .wrapping_add((component as u32).wrapping_mul(13))
}

impl RawSample for u8 {
    const PRECISION: c_int = 8;
    fn canary(component: usize, row: usize, col: usize) -> Self {
        ((0xA5 ^ canary_seed(component, row, col)) & 0xFF) as u8
    }
    fn to_i32(self) -> i32 {
        i32::from(self)
    }
    unsafe fn read_raw(cinfo: *mut c_void, image: *mut *mut *mut Self, max_lines: u32) -> u32 {
        jpeg_read_raw_data(cinfo, image, max_lines)
    }
    fn native_planes(jpeg: &[u8]) -> (Vec<Vec<i32>>, Vec<usize>) {
        let raw: libjpeg_turbo_rs::RawImage = libjpeg_turbo_rs::decompress_raw(jpeg)
            .unwrap_or_else(|e| panic!("decompress_raw: {e}"));
        let planes = raw
            .planes
            .iter()
            .map(|plane| plane.iter().map(|&s| i32::from(s)).collect())
            .collect();
        (planes, raw.plane_widths)
    }
}

impl RawSample for i16 {
    const PRECISION: c_int = 12;
    /// Negative, so no 12-bit sample (0..=4095) can ever equal it.
    fn canary(component: usize, row: usize, col: usize) -> Self {
        (-1 - (canary_seed(component, row, col) & 0x7FF) as i32) as i16
    }
    fn to_i32(self) -> i32 {
        i32::from(self)
    }
    unsafe fn read_raw(cinfo: *mut c_void, image: *mut *mut *mut Self, max_lines: u32) -> u32 {
        jpeg12_read_raw_data(cinfo, image, max_lines)
    }
    fn native_planes(jpeg: &[u8]) -> (Vec<Vec<i32>>, Vec<usize>) {
        let raw: libjpeg_turbo_rs::raw_data_12::RawImage12 =
            libjpeg_turbo_rs::raw_data_12::decompress_raw_12(jpeg)
                .unwrap_or_else(|e| panic!("decompress_raw_12: {e}"));
        let planes = raw
            .planes
            .iter()
            .map(|plane| plane.iter().map(|&s| i32::from(s)).collect())
            .collect();
        (planes, raw.plane_widths)
    }
}

/// One component as one raw-data decode delivered it.
#[derive(Debug, PartialEq)]
struct ComponentExtent {
    width_in_blocks: usize,
    height_in_blocks: usize,
    h_samp_factor: c_int,
    v_samp_factor: c_int,
    /// No sample past `width_in_blocks * 8` in any real row was written.
    guard_intact: bool,
    /// No sample of a row of an entirely dummy block row was written.
    dummy_rows_intact: bool,
    /// The block-aligned extent, row by row.
    samples: Vec<i32>,
}

/// A whole raw-data decode: `lines_per_imcu` and each component.
#[derive(Debug, PartialEq)]
struct ExtentRun {
    lines_per_imcu: u32,
    components: Vec<ComponentExtent>,
}

/// Decode `jpeg` through the shim's raw-data entry point for `T`, the way
/// the oracle drives stock libjpeg.
fn read_through_shim<T: RawSample>(jpeg: &[u8]) -> ExtentRun {
    let mut err: JpegErrorMgr = unsafe { std::mem::zeroed() };
    let mut cinfo: JpegDecompressPublic = unsafe { std::mem::zeroed() };
    cinfo.err = unsafe { jpeg_std_error(&mut err) };
    // Every later access goes through this pointer: the entry points mutate
    // the struct behind it, so reading `cinfo` by place would assume it
    // unchanged.
    let c: *mut JpegDecompressPublic = &mut cinfo;
    let cinfo_ptr: *mut c_void = c.cast();
    unsafe {
        jpeg_CreateDecompress(cinfo_ptr, 80, std::mem::size_of::<JpegDecompressPublic>());
        jpeg_mem_src(
            cinfo_ptr,
            jpeg.as_ptr(),
            jpeg.len() as std::os::raw::c_ulong,
        );
        assert_eq!(jpeg_read_header(cinfo_ptr, 1), JPEG_HEADER_OK);
    }
    // SAFETY: `c` points at the live, initialised `cinfo` above.
    assert_eq!(
        unsafe { (*c).data_precision },
        T::PRECISION,
        "fixture precision"
    );
    unsafe { (*c).raw_data_out = 1 };
    // No `jpeg_calc_output_dimensions`: the oracle makes none, and every
    // size below is read from what `jpeg_read_header` published (P4-303).
    assert_eq!(unsafe { jpeg_start_decompress(cinfo_ptr) }, 1);

    let num_components: usize = unsafe { (*c).num_components } as usize;
    let comp_info_ptr: *const JpegComponentInfoPublic = unsafe { (*c).comp_info };
    assert!(!comp_info_ptr.is_null() && num_components > 0);
    // Copied out: the entry points below take `cinfo` mutably.
    // `(h_samp_factor, v_samp_factor, width_in_blocks, height_in_blocks)`.
    let comp_info: Vec<(c_int, c_int, usize, usize)> = unsafe {
        std::slice::from_raw_parts(comp_info_ptr, num_components)
            .iter()
            .map(|comp: &JpegComponentInfoPublic| {
                (
                    comp.h_samp_factor,
                    comp.v_samp_factor,
                    comp.width_in_blocks as usize,
                    comp.height_in_blocks as usize,
                )
            })
            .collect()
    };
    let max_v: c_int = unsafe { (*c).max_v_samp_factor };
    // A zero here would make every read ask for, and return, zero lines,
    // and the loop below would never reach the last scanline.
    assert!(
        max_v > 0,
        "published max_v_samp_factor {max_v} after jpeg_start_decompress (P4-162, P4-303)"
    );
    let lines_per_imcu: u32 = (max_v as usize * DCTSIZE) as u32;

    let mut components: Vec<ComponentExtent> = Vec::with_capacity(num_components);
    let mut row_samples: Vec<usize> = Vec::with_capacity(num_components);
    let mut rows_per_call: Vec<usize> = Vec::with_capacity(num_components);
    let mut plane_rows: Vec<usize> = Vec::with_capacity(num_components);
    let mut slabs: Vec<Vec<T>> = Vec::with_capacity(num_components);
    for &(h, v, width_in_blocks, height_in_blocks) in &comp_info {
        assert!(
            width_in_blocks > 0 && height_in_blocks > 0,
            "published block counts {width_in_blocks}x{height_in_blocks} (P4-303, #736)"
        );
        row_samples.push(width_in_blocks * DCTSIZE);
        rows_per_call.push(v as usize * DCTSIZE);
        plane_rows.push(height_in_blocks * DCTSIZE);
        slabs.push(vec![
            T::canary(0, 0, 0);
            (width_in_blocks * DCTSIZE + GUARD)
                * v as usize
                * DCTSIZE
        ]);
        components.push(ComponentExtent {
            width_in_blocks,
            height_in_blocks,
            h_samp_factor: h,
            v_samp_factor: v,
            guard_intact: true,
            dummy_rows_intact: true,
            samples: vec![0; width_in_blocks * DCTSIZE * height_in_blocks * DCTSIZE],
        });
    }

    let mut imcu_row: usize = 0;
    loop {
        let (scanline, height): (u32, u32) = unsafe { ((*c).output_scanline, (*c).output_height) };
        if scanline >= height {
            break;
        }
        for (ci, slab) in slabs.iter_mut().enumerate() {
            let stride: usize = row_samples[ci] + GUARD;
            for (index, sample) in slab.iter_mut().enumerate() {
                *sample = T::canary(ci, index / stride, index % stride);
            }
        }
        let mut row_pointers: Vec<Vec<*mut T>> = slabs
            .iter_mut()
            .enumerate()
            .map(|(ci, slab)| {
                let stride: usize = row_samples[ci] + GUARD;
                let base: *mut T = slab.as_mut_ptr();
                // SAFETY: each offset is a row start inside `slab`.
                (0..rows_per_call[ci])
                    .map(|row| unsafe { base.add(row * stride) })
                    .collect()
            })
            .collect();
        let mut image: Vec<*mut *mut T> = row_pointers
            .iter_mut()
            .map(|rows| rows.as_mut_ptr())
            .collect();
        // SAFETY: `image` holds one array of `v_samp_factor * 8` row
        // pointers per component, each into a live slab.
        let got: u32 = unsafe { T::read_raw(cinfo_ptr, image.as_mut_ptr(), lines_per_imcu) };
        assert_eq!(got, lines_per_imcu, "iMCU row {imcu_row}: lines returned");
        let scanline_after: u32 = unsafe { (*c).output_scanline };
        assert!(
            scanline_after > scanline,
            "iMCU row {imcu_row}: output_scanline stayed at {scanline}"
        );

        for (ci, slab) in slabs.iter().enumerate() {
            let stride: usize = row_samples[ci] + GUARD;
            let first: usize = imcu_row * rows_per_call[ci];
            let component: &mut ComponentExtent = &mut components[ci];
            for row in 0..rows_per_call[ci] {
                let is_real: bool = first + row < plane_rows[ci];
                let untouched_from: usize = if is_real { row_samples[ci] } else { 0 };
                for col in untouched_from..stride {
                    if slab[row * stride + col] != T::canary(ci, row, col) {
                        if is_real {
                            component.guard_intact = false;
                        } else {
                            component.dummy_rows_intact = false;
                        }
                    }
                }
                if is_real {
                    let destination: usize = (first + row) * row_samples[ci];
                    for col in 0..row_samples[ci] {
                        component.samples[destination + col] = slab[row * stride + col].to_i32();
                    }
                }
            }
        }
        imcu_row += 1;
    }
    unsafe {
        jpeg_finish_decompress(cinfo_ptr);
        jpeg_destroy_decompress(cinfo_ptr);
    }
    ExtentRun {
        lines_per_imcu,
        components,
    }
}

/// Parse the oracle's `RAWEXT` report (format in the oracle's header).
fn parse_oracle_report(stdout: &[u8]) -> ExtentRun {
    let mut rest: &[u8] = stdout;
    let mut next_line = || -> Vec<i64> {
        let newline: usize = rest
            .iter()
            .position(|&byte| byte == b'\n')
            .expect("oracle header line");
        let line: String = String::from_utf8_lossy(&rest[..newline]).into_owned();
        rest = &rest[newline + 1..];
        line.split_whitespace()
            .filter(|field| *field != "RAWEXT")
            .map(|field| field.parse().expect("oracle number"))
            .collect()
    };
    let head: Vec<i64> = next_line();
    let (precision, num_components, lines_per_imcu) = (head[0], head[1] as usize, head[2] as u32);
    let mut components: Vec<ComponentExtent> = (0..num_components)
        .map(|_| {
            let fields: Vec<i64> = next_line();
            ComponentExtent {
                width_in_blocks: fields[0] as usize,
                height_in_blocks: fields[1] as usize,
                h_samp_factor: fields[2] as c_int,
                v_samp_factor: fields[3] as c_int,
                guard_intact: fields[4] == 1,
                dummy_rows_intact: fields[5] == 1,
                samples: Vec::new(),
            }
        })
        .collect();
    for component in &mut components {
        let count: usize =
            component.width_in_blocks * DCTSIZE * component.height_in_blocks * DCTSIZE;
        let bytes_per_sample: usize = if precision == 8 { 1 } else { 2 };
        assert!(
            rest.len() >= count * bytes_per_sample,
            "oracle wrote a short plane"
        );
        component.samples = rest[..count * bytes_per_sample]
            .chunks_exact(bytes_per_sample)
            .map(|chunk| match chunk {
                [byte] => i32::from(*byte),
                [low, high] => i32::from(i16::from_le_bytes([*low, *high])),
                _ => unreachable!("one or two bytes per sample"),
            })
            .collect();
        rest = &rest[count * bytes_per_sample..];
    }
    assert!(rest.is_empty(), "oracle wrote trailing bytes");
    ExtentRun {
        lines_per_imcu,
        components,
    }
}

/// The oracle's exit status for "12-bit asked of a libjpeg without the
/// 12-bit API" (before libjpeg-turbo 3.0).
const ORACLE_NO_12BIT_API: i32 = 3;

/// Run the stock-libjpeg oracle on `jpeg`, or `None` where no stock
/// development install exists, or where it predates the 12-bit API and a
/// 12-bit read was asked for. Both are refused when `LIBJPEG_TURBO_PREFIX`
/// says an install is provisioned (the first by `build_classic_oracle`).
fn read_through_stock(oracle: Option<&Path>, jpeg: &[u8], precision: c_int) -> Option<ExtentRun> {
    let oracle: &Path = oracle?;
    let dir = tempfile::tempdir().expect("tempdir for the oracle input");
    let input: PathBuf = dir.path().join("raw_extent_input.jpg");
    std::fs::write(&input, jpeg).expect("write the oracle input");
    let output = Command::new(oracle)
        .arg(&input)
        .arg(precision.to_string())
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", oracle.display()));
    if output.status.code() == Some(ORACLE_NO_12BIT_API) && !helpers::oracle_is_required() {
        eprintln!(
            "SKIP (C half of the 12-bit case): the stock libjpeg found predates the 12-bit \
             API; set LIBJPEG_TURBO_PREFIX to a 3.x install to make this a hard failure."
        );
        return None;
    }
    assert!(
        output.status.success(),
        "raw_data_extent_oracle exited {:?}:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    Some(parse_oracle_report(&output.stdout))
}

/// The oracle, built once per process: `build_classic_oracle` compiles into
/// one path per process and oracle, so tests building it concurrently would
/// run each other's half-written binary.
fn oracle() -> Option<PathBuf> {
    static ORACLE: OnceLock<Option<PathBuf>> = OnceLock::new();
    let oracle: Option<PathBuf> = ORACLE
        .get_or_init(|| helpers::build_classic_oracle("raw_data_extent_oracle"))
        .clone();
    if oracle.is_none() {
        eprintln!(
            "SKIP (C half only): no classic libjpeg development install found; set \
             LIBJPEG_TURBO_PREFIX to make this a hard failure."
        );
    }
    oracle
}

/// A 101x101 frame with structure in both directions, so the edge blocks
/// carry real AC energy into the padding columns and rows.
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

fn encode_grayscale() -> Vec<u8> {
    let luma: Vec<u8> = rgb_frame().chunks_exact(3).map(|px| px[1]).collect();
    libjpeg_turbo_rs::compress(
        &luma,
        WIDTH,
        HEIGHT,
        PixelFormat::Grayscale,
        90,
        Subsampling::S444,
    )
    .unwrap_or_else(|e| panic!("encode 101x101 grayscale: {e}"))
}

fn encode_12bit(subsampling: Subsampling) -> Vec<u8> {
    let samples: Vec<i16> = rgb_frame().iter().map(|&s| i16::from(s) * 16).collect();
    libjpeg_turbo_rs::compress_12bit(&samples, WIDTH, HEIGHT, 3, 90, subsampling)
        .unwrap_or_else(|e| panic!("encode 12-bit 101x101 {subsampling:?}: {e}"))
}

/// Run one case: the shim must leave every guard and dummy row untouched,
/// and — where the oracle runs — agree with stock on every published block
/// count and every sample inside the block-aligned extent.
fn check_case<T: RawSample>(label: &str, jpeg: &[u8], oracle: Option<&Path>) {
    let ours: ExtentRun = read_through_shim::<T>(jpeg);
    for (ci, component) in ours.components.iter().enumerate() {
        assert!(
            component.guard_intact,
            "{label}: component {ci} wrote past width_in_blocks * 8 = {} samples (P4-195, #615)",
            component.width_in_blocks * DCTSIZE
        );
        assert!(
            component.dummy_rows_intact,
            "{label}: component {ci} wrote rows of dummy block rows past \
             height_in_blocks * 8 = {} (P4-195, #615)",
            component.height_in_blocks * DCTSIZE
        );
    }
    // Every sample inside the extent must have been delivered, whether or
    // not the oracle runs: an under-copy leaves canaries there. The native
    // decode is the cache the entry point copies from, so this is a copy
    // check, not a C cross-check — that is the oracle's half below.
    let (native, native_widths): (Vec<Vec<i32>>, Vec<usize>) = T::native_planes(jpeg);
    assert_eq!(native.len(), ours.components.len(), "{label}: components");
    for (ci, component) in ours.components.iter().enumerate() {
        let row_samples: usize = component.width_in_blocks * DCTSIZE;
        let differing: usize = (0..component.height_in_blocks * DCTSIZE)
            .flat_map(|row| (0..row_samples).map(move |col| (row, col)))
            .filter(|&(row, col)| {
                component.samples[row * row_samples + col]
                    != native[ci][row * native_widths[ci] + col]
            })
            .count();
        assert_eq!(
            differing, 0,
            "{label}: component {ci}: {differing} samples inside the documented extent \
             were not delivered from the decoded plane"
        );
    }
    let Some(stock) = read_through_stock(oracle, jpeg, T::PRECISION) else {
        return;
    };
    for (ci, component) in stock.components.iter().enumerate() {
        assert!(
            component.guard_intact && component.dummy_rows_intact,
            "{label}: stock libjpeg wrote outside component {ci}'s documented extent — \
             the oracle's measurement of the contract no longer holds"
        );
    }
    assert_eq!(
        ours.lines_per_imcu, stock.lines_per_imcu,
        "{label}: lines per iMCU row"
    );
    assert_eq!(
        ours.components.len(),
        stock.components.len(),
        "{label}: components"
    );
    for (ci, (mine, theirs)) in ours.components.iter().zip(&stock.components).enumerate() {
        assert_eq!(
            (
                mine.width_in_blocks,
                mine.height_in_blocks,
                mine.h_samp_factor,
                mine.v_samp_factor
            ),
            (
                theirs.width_in_blocks,
                theirs.height_in_blocks,
                theirs.h_samp_factor,
                theirs.v_samp_factor
            ),
            "{label}: component {ci} geometry (blocks wide, blocks high, h, v)"
        );
        let mismatches: usize = mine
            .samples
            .iter()
            .zip(&theirs.samples)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            mismatches, 0,
            "{label}: component {ci}: {mismatches} samples inside the block-aligned extent \
             differ from stock libjpeg's raw output"
        );
    }
}

/// Issue #615 (P4-195): the manual's own example. Y is 13 blocks wide and
/// high (104 samples) where the MCU grid is 112; chroma is 7 blocks either
/// way.
#[test]
fn raw_data_8bit_4_2_0_writes_only_the_documented_extent() {
    let oracle: Option<PathBuf> = oracle();
    check_case::<u8>(
        "8-bit 4:2:0",
        &encode_8bit(Subsampling::S420),
        oracle.as_deref(),
    );
}

/// Issue #615 (P4-195): the 12-bit twin, whose pre-fix overrun was twice the
/// bytes (`copy_nonoverlapping` counts `i16` items).
#[test]
fn raw_data_12bit_4_2_0_writes_only_the_documented_extent() {
    let oracle: Option<PathBuf> = oracle();
    check_case::<i16>(
        "12-bit 4:2:0",
        &encode_12bit(Subsampling::S420),
        oracle.as_deref(),
    );
}

/// Issue #615 (P4-195): the other sampling geometries separate the two
/// bounds. 4:2:2 has dummy columns only, 4:4:0 dummy rows only, 4:1:1 a
/// luma ratio of 4 (104 of 128 columns), and 4:4:4 / grayscale none.
#[test]
fn raw_data_8bit_other_geometries_write_only_the_documented_extent() {
    let oracle: Option<PathBuf> = oracle();
    for (label, subsampling) in [
        ("8-bit 4:2:2", Subsampling::S422),
        ("8-bit 4:4:0", Subsampling::S440),
        ("8-bit 4:1:1", Subsampling::S411),
        ("8-bit 4:4:4", Subsampling::S444),
    ] {
        check_case::<u8>(label, &encode_8bit(subsampling), oracle.as_deref());
    }
    check_case::<u8>("8-bit grayscale", &encode_grayscale(), oracle.as_deref());
}

/// Issue #615 (P4-195): 12-bit with dummy columns only.
#[test]
fn raw_data_12bit_4_2_2_writes_only_the_documented_extent() {
    let oracle: Option<PathBuf> = oracle();
    check_case::<i16>(
        "12-bit 4:2:2",
        &encode_12bit(Subsampling::S422),
        oracle.as_deref(),
    );
}

//! P4-355: `tj3LoadImage8` and `tjLoadImage` on files whose header names an
//! image that is not in them.
//!
//! The loaders are the root crate's, and its `tests/image_io_header_limits.rs`
//! covers their arithmetic. This file covers what a C caller sees: NULL with a
//! reason instead of an aborted process, untouched outputs, and the same
//! decision as stock TurboJPEG for the same file. The PNG cases are here
//! because CI builds this crate's tests with `--features png` and the root
//! crate's without.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

mod helpers;

use libjpeg_turbo_rs_capi::{
    tj3Destroy, tj3Free, tj3GetErrorStr, tj3Init, tj3LoadImage8, tjGetErrorStr2, tjLoadImage,
};

const TJINIT_COMPRESS: c_int = 0;
const TJPF_UNKNOWN: c_int = -1;
const TJPF_BGR: c_int = 1;
const TJPF_GRAY: c_int = 6;

thread_local! {
    /// The largest request this thread has made since a test reset it.
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

struct WatchedAllocator;

// SAFETY: every path forwards to `System` unchanged. The cell is
// `const`-initialised and has no destructor, so using it does not allocate.
unsafe impl GlobalAlloc for WatchedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn note(size: usize) {
    LARGEST.with(|largest| largest.set(largest.get().max(size)));
}

#[global_allocator]
static GLOBAL: WatchedAllocator = WatchedAllocator;

/// A directory for this test's files, removed with the value.
struct WorkDir(PathBuf);

impl WorkDir {
    fn new(name: &str) -> Self {
        let path: PathBuf = std::env::temp_dir().join(format!(
            "libjpeg_turbo_rs_p4355_{name}_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).expect("create the work directory");
        Self(path)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path: PathBuf = self.0.join(name);
        std::fs::write(&path, bytes).expect("write a test file");
        path
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The two headers of an uncompressed bottom-up BMP, 54 bytes.
fn bmp_header(width: i32, height: i32, bits_per_pixel: u16) -> Vec<u8> {
    let mut file: Vec<u8> = b"BM\0\0\0\0\0\0\0\0\x36\0\0\0\x28\0\0\0".to_vec();
    file.extend_from_slice(&width.to_le_bytes());
    file.extend_from_slice(&height.to_le_bytes());
    file.extend_from_slice(&1u16.to_le_bytes());
    file.extend_from_slice(&bits_per_pixel.to_le_bytes());
    file.extend_from_slice(&[0u8; 24]);
    assert_eq!(file.len(), 54);
    file
}

/// A complete 24-bit BMP with its row padding.
fn bmp_file(width: usize, height: usize) -> Vec<u8> {
    let mut file: Vec<u8> = bmp_header(width as i32, height as i32, 24);
    for y in 0..height {
        let mut row: Vec<u8> = (0..width * 3).map(|i: usize| (y * 31 + i) as u8).collect();
        row.resize((width * 3).next_multiple_of(4), 0);
        file.extend_from_slice(&row);
    }
    file
}

fn pnm_file(header: &str, samples: usize) -> Vec<u8> {
    let mut file: Vec<u8> = header.as_bytes().to_vec();
    file.extend((0..samples).map(|i: usize| (i * 7) as u8));
    file
}

/// Files whose header claims more than they hold, by name.
fn files_without_their_image() -> Vec<(&'static str, Vec<u8>)> {
    let whole: Vec<u8> = bmp_file(5, 3);
    vec![
        // 3 * 10^18 bytes, more than any machine has.
        ("1g.bmp", bmp_header(1_000_000_000, 1_000_000_000, 24)),
        // More than `isize::MAX`.
        ("max.bmp", bmp_header(i32::MAX, i32::MAX, 32)),
        ("65500.bmp", bmp_header(65_500, 65_500, 24)),
        ("100.bmp", bmp_header(100, 100, 32)),
        ("short.bmp", whole[..whole.len() - 2].to_vec()),
        ("wraps.ppm", pnm_file("P6\n4294967296 4294967296\n255\n", 0)),
        (
            "wraps_to_2.ppm",
            pnm_file("P6\n6148914691236517206 1\n255\n", 2),
        ),
        ("no_columns.pgm", pnm_file("P5\n0 3\n255\n", 0)),
        ("no_rows.ppm", pnm_file("P6\n3 0\n255\n", 0)),
        // Its height does not even fit the `int` it would be returned in.
        ("only_rows.pgm", pnm_file("P5\n0 4294967297\n255\n", 0)),
        ("short.pgm", pnm_file("P5\n4 3\n255\n", 11)),
        // 859 TB, more than the address space.
        ("claims_2g_rows.png", png_claiming(100_000, i32::MAX as u32)),
        // 17 GB, which macOS and an overcommitting Linux hand out.
        ("claims_65000.png", png_claiming(65_000, 65_000)),
        // 64 bytes of pixels, and a frame of 4. Only `png` 0.17 read it, as
        // 4 bytes published as 4 x 4 pixels.
        ("small_frame.png", png_with_a_smaller_first_frame(4, 4)),
    ]
}

/// A structurally valid RGBA PNG that claims `width` x `height` pixels and
/// carries one of them.
fn png_claiming(width: u32, height: u32) -> Vec<u8> {
    png_file(width, height, &[])
}

/// The same as an animation whose first frame is that one pixel. Its frame
/// control chunk says so, and the image data is complete for the frame.
fn png_with_a_smaller_first_frame(width: u32, height: u32) -> Vec<u8> {
    let animation: Vec<u8> = png_chunk(b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0]);
    let mut frame: Vec<u8> = vec![0; 26]; // sequence number, offsets, delays: 0
    frame[7] = 1; // width
    frame[11] = 1; // height
    png_file(
        width,
        height,
        &[animation, png_chunk(b"fcTL", &frame)].concat(),
    )
}

fn png_file(width: u32, height: u32, before_the_data: &[u8]) -> Vec<u8> {
    let mut header: Vec<u8> = Vec::new();
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    // 8 bits, RGBA, not interlaced.
    header.extend_from_slice(&[8, 6, 0, 0, 0]);
    // zlib: one final stored block of five bytes, then its Adler-32.
    let data: [u8; 16] = [
        0x78, 0x01, 1, 5, 0, 0xFA, 0xFF, 0, 1, 2, 3, 4, 0x00, 0x19, 0x00, 0x0B,
    ];
    [
        b"\x89PNG\r\n\x1a\n",
        &png_chunk(b"IHDR", &header)[..],
        before_the_data,
        &png_chunk(b"IDAT", &data),
        &png_chunk(b"IEND", &[]),
    ]
    .concat()
}

fn png_chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let body: Vec<u8> = [&kind[..], data].concat();
    [
        &(data.len() as u32).to_be_bytes()[..],
        &body,
        &crc32(&body).to_be_bytes(),
    ]
    .concat()
}

/// The CRC every PNG chunk ends with.
fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |crc: u32, &byte: &u8| {
        (0..8).fold(crc ^ u32::from(byte), |crc: u32, _| {
            (crc >> 1) ^ if crc & 1 == 1 { 0xEDB8_8320 } else { 0 }
        })
    })
}

/// One line for a file, in the words of `examples/image_loader_oracle.c`.
fn our_line(directory: &Path, name: &str) -> String {
    let path: CString = CString::new(directory.join(name).to_str().expect("utf-8")).expect("path");
    let (mut width, mut height, mut format): (c_int, c_int, c_int) = (0, 0, TJPF_UNKNOWN);
    // SAFETY: a live handle, a NUL-terminated path and three live outputs. A
    // returned buffer holds `width * height` pixels at an alignment of 1.
    unsafe {
        let handle: *mut c_void = tj3Init(TJINIT_COMPRESS);
        let pixels: *mut u8 = tj3LoadImage8(
            handle,
            path.as_ptr(),
            &mut width,
            1,
            &mut height,
            &mut format,
        );
        tj3Destroy(handle);
        if pixels.is_null() {
            return format!("{name} refused\n");
        }
        let channels: usize = match format {
            TJPF_GRAY => 1,
            0..=TJPF_BGR => 3,
            _ => 4,
        };
        let size: usize = width as usize * height as usize * channels;
        let hash: u64 = std::slice::from_raw_parts(pixels, size)
            .iter()
            .fold(14_695_981_039_346_656_037, |hash: u64, &byte: &u8| {
                (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211)
            });
        tj3Free(pixels as *mut c_void);
        format!("{name} {width}x{height} format {format} {hash:016x}\n")
    }
}

/// The same files are read, with the same pixels, and the same files are
/// refused, as by stock TurboJPEG.
///
/// Left out are the complete files that only this loader reads, as before: a
/// BMP stored top row first or without the padding of its last row, and any
/// image wider or higher than upstream's 65500.
#[test]
fn files_are_read_and_refused_as_by_stock_turbojpeg() {
    let work: WorkDir = WorkDir::new("oracle");
    let mut files: Vec<(String, Vec<u8>)> = files_without_their_image()
        .into_iter()
        .map(|(name, bytes)| (name.to_string(), bytes))
        .collect();
    let refused: usize = files.len();
    for (width, height) in [(1, 1), (2, 3), (3, 2), (4, 4), (5, 3), (64, 33)] {
        let size: String = format!("{width}x{height}");
        files.push((format!("{size}.bmp"), bmp_file(width, height)));
        for (magic, components) in [("P5", 1), ("P6", 3)] {
            files.push((
                format!("{size}.{magic}"),
                pnm_file(
                    &format!("{magic}\n{width} {height}\n255\n"),
                    width * height * components,
                ),
            ));
        }
    }
    let ours: String = files
        .iter()
        .map(|(name, bytes)| {
            work.write(name, bytes);
            our_line(&work.0, name)
        })
        .collect();
    assert_eq!(
        ours.lines()
            .filter(|line: &&str| line.ends_with("refused"))
            .count(),
        refused,
        "a complete file was refused, or an incomplete one read:\n{ours}"
    );

    let Some(oracle) = helpers::build_oracle("image_loader_oracle") else {
        eprintln!(
            "SKIP: no TurboJPEG 3 development install found; the C half of \
             P4-355 cannot be built. Set LIBJPEG_TURBO_PREFIX to make this a \
             hard failure."
        );
        return;
    };
    let mut args: Vec<&str> = vec![work.0.to_str().expect("utf-8")];
    args.extend(files.iter().map(|(name, _)| name.as_str()));
    let stock: String = helpers::run_oracle(&oracle, &args);
    assert_eq!(ours, stock, "tj3LoadImage8 differs from stock TurboJPEG");
}

fn message(text: *const c_char) -> String {
    // SAFETY: both error entry points return a NUL-terminated string.
    unsafe { CStr::from_ptr(text) }
        .to_string_lossy()
        .into_owned()
}

/// The size a header claims does not reach the allocator, whether or not the
/// machine would serve it. The PNG reader keeps a few rows, and the widest one
/// here has 400 kB.
#[test]
fn a_header_alone_requests_no_image() {
    let work: WorkDir = WorkDir::new("requests");
    for (name, bytes) in files_without_their_image() {
        work.write(name, &bytes);
        LARGEST.with(|largest| largest.set(0));
        assert_eq!(our_line(&work.0, name), format!("{name} refused\n"));
        let largest: usize = LARGEST.with(Cell::get);
        assert!(largest < 1 << 20, "{name}: asked for {largest} bytes");
    }
}

/// A refusal says why, and leaves the caller's variables alone.
#[test]
fn a_refused_file_has_a_reason_and_leaves_the_outputs() {
    let work: WorkDir = WorkDir::new("outputs");
    for (name, bytes) in files_without_their_image() {
        let path: PathBuf = work.write(name, &bytes);
        let path: CString = CString::new(path.to_str().expect("utf-8")).expect("path");
        let (mut width, mut height, mut format): (c_int, c_int, c_int) = (-7, -8, TJPF_UNKNOWN);
        // SAFETY: as in `our_line`; the legacy form takes no handle.
        let (modern, reason, legacy, legacy_reason): (*mut u8, String, *mut u8, String) = unsafe {
            let handle: *mut c_void = tj3Init(TJINIT_COMPRESS);
            let modern: *mut u8 = tj3LoadImage8(
                handle,
                path.as_ptr(),
                &mut width,
                1,
                &mut height,
                &mut format,
            );
            let reason: String = message(tj3GetErrorStr(handle));
            tj3Destroy(handle);
            let legacy: *mut u8 =
                tjLoadImage(path.as_ptr(), &mut width, 1, &mut height, &mut format, 0);
            let legacy_reason: String = message(tjGetErrorStr2(std::ptr::null_mut()));
            (modern, reason, legacy, legacy_reason)
        };
        assert!(modern.is_null() && legacy.is_null(), "{name}: loaded");
        assert_eq!(
            (width, height, format),
            (-7, -8, TJPF_UNKNOWN),
            "{name}: an output changed"
        );
        for reason in [reason, legacy_reason] {
            assert!(
                !reason.is_empty() && reason != "No error",
                "{name}: refused with {reason:?}"
            );
        }
    }
}

/// Deflate cannot turn one byte into more than 1032, so a frame that needs
/// more is refused before its buffer is requested. An image as compressible
/// as a PNG can be has to stay on the right side of that line.
#[cfg(feature = "png")]
#[test]
fn the_most_compressible_png_still_loads() {
    use libjpeg_turbo_rs_capi::inner::{load_image_from_bytes, save_png, LoadedImage, PixelFormat};

    let work: WorkDir = WorkDir::new("flat_png");
    const SIDE: usize = 4000;
    let flat: Vec<u8> = vec![0; SIDE * SIDE];
    let path: PathBuf = work.0.join("flat.png");
    save_png(&path, &flat, SIDE, SIDE, PixelFormat::Grayscale).expect("save");
    let file: Vec<u8> = std::fs::read(&path).expect("read");
    let ratio: usize = flat.len() / file.len();
    assert!(ratio > 500, "only {ratio} to 1: too weak a test");
    let image: LoadedImage = load_image_from_bytes(&file).expect("a complete PNG");
    assert_eq!((image.width, image.height), (SIDE, SIDE));
    assert!(image.pixels == flat, "pixels changed");
}

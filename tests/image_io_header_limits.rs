//! P4-355: the image file loaders and savers against sizes that a file header
//! or a caller made up.
//!
//! The BMP loader took its pixel buffer from the header before it looked at
//! the file. A 54-byte file that claims 10^9 x 10^9 pixels ended the process
//! (a refused `Vec::with_capacity` aborts), and one that claims `i32::MAX`
//! squared panicked. The PPM loader multiplied width, height and components
//! without a check, so a 29-byte file that claims 2^32 x 2^32 pixels loaded
//! as an image of that size with no pixels in it. The savers compared the
//! caller's buffer with the same kind of product.
//!
//! The allocator below makes the first half visible on every machine: it
//! notes the largest request, so a size the machine happens to serve fails
//! too, and it can refuse one size, so that a refusal needs no huge file.
//!
//! The file also runs on `wasm32-wasip1`, where `usize` has 32 bits and the
//! products wrap at sizes that ordinary files have.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::PathBuf;

use libjpeg_turbo_rs::{
    load_image_from_bytes, load_ppm_12bit_from_bytes, load_ppm_16bit_from_bytes, save_bmp,
    save_ppm, save_ppm_12bit, save_ppm_16bit, JpegError, LoadedImage, PixelFormat, Result,
};

mod helpers;

use helpers::TempFile;

thread_local! {
    /// The largest request of this thread since [`largest_request`] began.
    static LARGEST: Cell<usize> = const { Cell::new(0) };
    /// The one size refused on this thread, if any: exact for the reasons
    /// `tests/miri_alloc_failure.rs` gives.
    static REFUSED: Cell<Option<usize>> = const { Cell::new(None) };
}

struct WatchedAllocator;

// SAFETY: every path forwards to `System` unchanged or returns null, which
// `GlobalAlloc` documents as the failure signal. The cells are
// `const`-initialised and have no destructor, so using them does not allocate.
unsafe impl GlobalAlloc for WatchedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if !admit(layout.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if !admit(layout.size()) {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if !admit(new_size) {
            return std::ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// Note a request, and say whether to serve it.
fn admit(size: usize) -> bool {
    LARGEST.with(|largest| largest.set(largest.get().max(size)));
    REFUSED.with(|refused| refused.get() != Some(size))
}

#[global_allocator]
static GLOBAL: WatchedAllocator = WatchedAllocator;

/// What `call` returns, and the largest allocation it asked for.
fn largest_request<T>(call: impl FnOnce() -> T) -> (T, usize) {
    LARGEST.with(|largest| largest.set(0));
    let result: T = call();
    (result, LARGEST.with(Cell::get))
}

/// What `call` returns when every request for exactly `size` bytes is refused.
fn refusing<T>(size: usize, call: impl FnOnce() -> T) -> T {
    REFUSED.with(|refused| refused.set(Some(size)));
    let result: T = call();
    REFUSED.with(|refused| refused.set(None));
    result
}

/// The two headers of an uncompressed BMP, 54 bytes, that put the pixel data
/// `gap` bytes after them. A negative height stores the top row first.
fn bmp_header(width: i32, height: i32, bits_per_pixel: u16, gap: u32) -> Vec<u8> {
    let mut file: Vec<u8> = Vec::with_capacity(54);
    file.extend_from_slice(b"BM");
    file.extend_from_slice(&[0u8; 8]); // file size and reserved words: not read
    file.extend_from_slice(&(54 + gap).to_le_bytes());
    file.extend_from_slice(&40u32.to_le_bytes());
    file.extend_from_slice(&width.to_le_bytes());
    file.extend_from_slice(&height.to_le_bytes());
    file.extend_from_slice(&1u16.to_le_bytes());
    file.extend_from_slice(&bits_per_pixel.to_le_bytes());
    file.extend_from_slice(&[0u8; 24]); // BI_RGB, sizes, densities, colours
    assert_eq!(file.len(), 54);
    file
}

/// A complete BMP with a different value in every sample of a small image,
/// and the pixels a loader has to return for it.
fn bmp_file(
    width: usize,
    height: usize,
    channels: usize,
    top_down: bool,
    gap: usize,
) -> (Vec<u8>, Vec<u8>) {
    let signed_height: i32 = if top_down {
        -(height as i32)
    } else {
        height as i32
    };
    let mut file: Vec<u8> =
        bmp_header(width as i32, signed_height, channels as u16 * 8, gap as u32);
    file.resize(54 + gap, 0xEE);
    let row_bytes: usize = width * channels;
    let pixels: Vec<u8> = (0..height * row_bytes).map(|i: usize| i as u8).collect();
    for stored in 0..height {
        let y: usize = if top_down {
            stored
        } else {
            height - 1 - stored
        };
        let mut row: Vec<u8> = pixels[y * row_bytes..][..row_bytes].to_vec();
        for pixel in row.chunks_exact_mut(channels) {
            pixel.swap(0, 2); // stored blue first; alpha stays last
        }
        row.resize(row_bytes.next_multiple_of(4), 0xAA);
        file.extend_from_slice(&row);
    }
    (file, pixels)
}

/// A file of 54 bytes holds no image. Nothing about the size its header names
/// is known to be true, so no size of it may reach the allocator.
#[test]
fn a_bmp_header_alone_requests_no_image() {
    const SIZES: [(i32, i32); 8] = [
        (1_000_000_000, 1_000_000_000), // 3 * 10^18 bytes: no machine has them
        (i32::MAX, i32::MAX),           // more than a `Vec` can hold
        (i32::MAX, i32::MIN),           // the same, stored top row first
        (i32::MAX, 1),
        (1, i32::MAX),
        (65_500, 65_500), // 13 GB, which macOS and an overcommitting Linux serve
        (40_000, -40_000),
        (100, 100),
    ];
    for (width, height) in SIZES {
        for bits_per_pixel in [24, 32] {
            let file: Vec<u8> = bmp_header(width, height, bits_per_pixel, 0);
            let (loaded, largest): (Result<LoadedImage>, usize) =
                largest_request(|| load_image_from_bytes(&file));
            let name: String = format!("{width}x{height} at {bits_per_pixel} bits");
            assert!(loaded.is_err(), "{name}: loaded from a header alone");
            assert!(largest < 1024, "{name}: asked for {largest} bytes");
        }
    }
}

/// The other header a file can lie in: the offset of the pixel data.
#[test]
fn a_bmp_whose_pixels_start_after_its_end_is_refused() {
    for offset in [55u32, 56, 1 << 20, u32::MAX - 3, u32::MAX] {
        let mut file: Vec<u8> = bmp_header(1, 1, 24, 0);
        file[10..14].copy_from_slice(&offset.to_le_bytes());
        file.extend_from_slice(&[1, 2]); // two of the three bytes of the pixel
        let loaded: Result<LoadedImage> = load_image_from_bytes(&file);
        assert!(
            matches!(loaded, Err(JpegError::UnexpectedEof)),
            "pixels at {offset}: {loaded:?}"
        );
    }
}

/// Which files are complete has not changed: every byte up to the last pixel
/// has to be there, and the padding after the last stored row may be missing.
#[test]
fn a_bmp_loads_exactly_when_its_last_pixel_is_there() {
    for channels in [3usize, 4] {
        for (width, height) in [(1, 1), (2, 1), (3, 2), (4, 3), (5, 3), (1, 4)] {
            for top_down in [false, true] {
                for gap in [0usize, 7] {
                    let (file, pixels): (Vec<u8>, Vec<u8>) =
                        bmp_file(width, height, channels, top_down, gap);
                    let padding: usize = (width * channels).next_multiple_of(4) - width * channels;
                    let name: String = format!(
                        "{width}x{height}x{channels}, top_down {top_down}, gap {gap}, \
                         {} bytes",
                        file.len()
                    );
                    for missing in 0..=padding {
                        let image: LoadedImage =
                            load_image_from_bytes(&file[..file.len() - missing])
                                .unwrap_or_else(|e| panic!("{name}, {missing} missing: {e}"));
                        assert_eq!((image.width, image.height), (width, height), "{name}");
                        assert_eq!(image.pixels, pixels, "{name}, {missing} missing");
                    }
                    let short: Result<LoadedImage> =
                        load_image_from_bytes(&file[..file.len() - padding - 1]);
                    assert!(
                        matches!(short, Err(JpegError::UnexpectedEof)),
                        "{name}: one pixel byte short gave {short:?}"
                    );
                }
            }
        }
    }
}

/// `width * height * components` has to be the real product. 2^(bits/2)
/// squared is 0 after a wrap, and `usize::MAX / 3 + 1` pixels of three bytes
/// are 2.
#[test]
fn a_ppm_whose_size_wraps_is_refused() {
    let half: u64 = 1 << (usize::BITS / 2);
    let third: usize = usize::MAX / 3 + 1;
    for (header, samples) in [
        (format!("P5\n{half} {half}\n255\n"), 0),
        (format!("P6\n{half} {half}\n255\n"), 0),
        (format!("P6\n{third} 1\n255\n"), 2),
        (format!("P6\n1 {third}\n255\n"), 2),
    ] {
        let mut file: Vec<u8> = header.clone().into_bytes();
        file.resize(file.len() + samples, 0);
        let loaded: Result<LoadedImage> = load_image_from_bytes(&file);
        assert!(
            loaded.is_err(),
            "{header:?} with {samples} bytes loaded: {loaded:?}"
        );

        let wide: String = header.replace("255", "4095");
        let mut file: Vec<u8> = wide.clone().into_bytes();
        file.resize(file.len() + 2 * samples, 0);
        assert!(load_ppm_12bit_from_bytes(&file).is_err(), "{wide:?}");
        assert!(load_ppm_16bit_from_bytes(&file).is_err(), "{wide:?}");
    }
}

/// Without rows or columns there is nothing to check the other dimension
/// against: `P5 0 4294967297` was an image of that height. Upstream refuses
/// both (`rdppm.c:731`).
#[test]
fn a_ppm_without_rows_or_columns_is_refused() {
    for size in ["0 0", "0 3", "3 0", "0 4294967297", "4294967297 0"] {
        for magic in ["P5", "P6"] {
            let file: String = format!("{magic}\n{size}\n255\n");
            let loaded: Result<LoadedImage> = load_image_from_bytes(file.as_bytes());
            assert!(loaded.is_err(), "{file:?} loaded: {loaded:?}");
            let file: String = format!("{magic}\n{size}\n4095\n");
            assert!(
                load_ppm_12bit_from_bytes(file.as_bytes()).is_err()
                    && load_ppm_16bit_from_bytes(file.as_bytes()).is_err(),
                "{file:?} loaded"
            );
        }
    }
}

/// A PPM one byte short, for the three sample widths.
#[test]
fn a_ppm_loads_exactly_when_its_last_sample_is_there() {
    for (magic, components) in [("P5", 1usize), ("P6", 3)] {
        let pixels: Vec<u8> = (1..=12 * components as u8).collect();
        let mut file: Vec<u8> = format!("{magic}\n4 3\n255\n").into_bytes();
        file.extend_from_slice(&pixels);
        let image: LoadedImage = load_image_from_bytes(&file).expect("complete file");
        assert_eq!((image.width, image.height), (4, 3));
        assert_eq!(image.pixels, pixels);
        assert!(matches!(
            load_image_from_bytes(&file[..file.len() - 1]),
            Err(JpegError::UnexpectedEof)
        ));

        let mut file: Vec<u8> = format!("{magic}\n4 3\n4095\n").into_bytes();
        file.extend(pixels.iter().flat_map(|&v: &u8| [v % 16, v]));
        let samples: Vec<u16> = pixels
            .iter()
            .map(|&v: &u8| u16::from(v % 16) << 8 | u16::from(v))
            .collect();
        assert_eq!(
            load_ppm_16bit_from_bytes(&file).expect("16 bits").pixels,
            samples
        );
        assert!(load_ppm_12bit_from_bytes(&file).is_ok());
        let short: &[u8] = &file[..file.len() - 1];
        assert!(matches!(
            load_ppm_12bit_from_bytes(short),
            Err(JpegError::UnexpectedEof)
        ));
        assert!(matches!(
            load_ppm_16bit_from_bytes(short),
            Err(JpegError::UnexpectedEof)
        ));
    }
}

/// A saver must not take an empty buffer for an image whose size wraps to 0,
/// or write a header for a size the format cannot hold. It also must not
/// leave a file behind.
#[test]
fn a_saver_refuses_a_size_it_cannot_hold() {
    let half: usize = 1 << (usize::BITS / 2);
    let refused = |name: &str, save: &dyn Fn(&PathBuf) -> Result<()>| {
        let target: TempFile = TempFile::new(name);
        let path: PathBuf = target.path().to_path_buf();
        let result: Result<()> = save(&path);
        assert!(result.is_err(), "{name}: saved");
        assert!(!path.exists(), "{name}: refused, but left a file");
    };
    refused("wrap.bmp", &|path: &PathBuf| {
        save_bmp(path, &[], half, half, PixelFormat::Grayscale)
    });
    refused("wrap.ppm", &|path: &PathBuf| {
        save_ppm(path, &[], half, half, PixelFormat::Rgb)
    });
    refused("wrap12.pgm", &|path: &PathBuf| {
        save_ppm_12bit(path, &[], half, half, 1)
    });
    refused("wrap16.ppm", &|path: &PathBuf| {
        save_ppm_16bit(path, &[], half, half, 3, u16::MAX)
    });
    // `biWidth` and `biHeight` are signed 32-bit fields.
    refused("wide.bmp", &|path: &PathBuf| {
        save_bmp(path, &[], i32::MAX as usize + 1, 0, PixelFormat::Rgb)
    });
    refused("tall.bmp", &|path: &PathBuf| {
        save_bmp(path, &[], 0, i32::MAX as usize + 1, PixelFormat::Rgb)
    });
    #[cfg(feature = "png")]
    refused("wrap.png", &|path: &PathBuf| {
        libjpeg_turbo_rs::save_png(path, &[], half, half, PixelFormat::Grayscale)
    });
}

/// The allocator may refuse a size that is honest, too. That is an error the
/// caller can handle, not the end of the process.
#[test]
fn a_refused_buffer_is_an_error() {
    const SIDE: usize = 64;
    const PIXELS: usize = SIDE * SIDE;
    fn check<T: std::fmt::Debug>(name: &str, size: usize, call: impl Fn() -> Result<T>) {
        assert!(call().is_ok(), "{name}: the input is not valid");
        match refusing(size, &call) {
            Err(JpegError::AllocationFailed { bytes, .. }) => {
                assert_eq!(bytes, size as u64, "{name}")
            }
            other => panic!("{name}: a refused {size}-byte request gave {other:?}"),
        }
        assert!(call().is_ok(), "{name}: the refusal outlived itself");
    }

    for channels in [3usize, 4] {
        let (file, _): (Vec<u8>, Vec<u8>) = bmp_file(SIDE, SIDE, channels, false, 0);
        check("BMP", PIXELS * channels, || load_image_from_bytes(&file));
    }
    for (magic, components) in [("P5", 1usize), ("P6", 3)] {
        let mut file: Vec<u8> = format!("{magic}\n{SIDE} {SIDE}\n255\n").into_bytes();
        file.resize(file.len() + PIXELS * components, 9);
        check("PPM", PIXELS * components, || load_image_from_bytes(&file));

        let mut file: Vec<u8> = format!("{magic}\n{SIDE} {SIDE}\n4095\n").into_bytes();
        file.resize(file.len() + 2 * PIXELS * components, 9);
        let size: usize = 2 * PIXELS * components;
        check("12-bit PPM", size, || load_ppm_12bit_from_bytes(&file));
        check("16-bit PPM", size, || load_ppm_16bit_from_bytes(&file));

        let samples: Vec<i16> = vec![2049; PIXELS * components];
        let target: TempFile = TempFile::new("refused12.ppm");
        check("saving 12 bits", size, || {
            save_ppm_12bit(target.path(), &samples, SIDE, SIDE, components)
        });
    }
}

/// C cross-validation: stock `cjpeg` reads the same files. It refuses every
/// one that is refused here, and reads the complete ones.
///
/// Two complete BMPs are left out because upstream's reader is stricter there
/// and always was: it wants the padding of the last row, and it reads no
/// top-down file (`rdbmp.c:519`).
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn stock_cjpeg_refuses_the_same_files() {
    let cjpeg: PathBuf = require_c_tool!("cjpeg");
    let (complete, _): (Vec<u8>, Vec<u8>) = bmp_file(5, 3, 3, false, 0);
    let mut gray: Vec<u8> = b"P5\n4 3\n255\n".to_vec();
    gray.extend(0..12u8);

    let files: [(&str, Vec<u8>, bool); 11] = [
        (
            "claims_1g.bmp",
            bmp_header(1_000_000_000, 1_000_000_000, 24, 0),
            false,
        ),
        (
            "claims_max.bmp",
            bmp_header(i32::MAX, i32::MAX, 32, 0),
            false,
        ),
        ("claims_65500.bmp", bmp_header(65_500, 65_500, 24, 0), false),
        ("claims_100.bmp", bmp_header(100, 100, 24, 0), false),
        ("short.bmp", complete[..complete.len() - 2].to_vec(), false),
        ("complete.bmp", complete.clone(), true),
        (
            "wraps.ppm",
            b"P6\n4294967296 4294967296\n255\n".to_vec(),
            false,
        ),
        ("no_columns.pgm", b"P5\n0 3\n255\n".to_vec(), false),
        ("no_rows.ppm", b"P6\n3 0\n255\n".to_vec(), false),
        ("short.pgm", gray[..gray.len() - 1].to_vec(), false),
        ("complete.pgm", gray.clone(), true),
    ];
    for (name, file, readable) in files {
        let source: TempFile = TempFile::new(name);
        source.write_bytes(&file);
        let target: TempFile = TempFile::new("cross.jpg");
        let output: std::process::Output = std::process::Command::new(&cjpeg)
            .arg("-outfile")
            .arg(target.path())
            .arg(source.path())
            .output()
            .expect("run cjpeg");
        let ours: Result<LoadedImage> = load_image_from_bytes(&file);
        assert_eq!(
            (output.status.success(), ours.is_ok()),
            (readable, readable),
            "{name}: cjpeg said {:?}, the loader {:?}",
            String::from_utf8_lossy(&output.stderr),
            ours.map(|image: LoadedImage| (image.width, image.height)),
        );
    }
}

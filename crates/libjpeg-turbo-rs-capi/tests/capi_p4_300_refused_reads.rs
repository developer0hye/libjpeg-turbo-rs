//! P4-300: a classic read of an image that the library cannot decode raises
//! `error_exit`.
//!
//! The scanline and raw-data reads return 0, and `jpeg_read_coefficients`
//! returns NULL, when the source is suspended. The reads of more than 8 bits,
//! both raw-data reads and `jpeg_read_coefficients` gave the same answer for a
//! file that they refuse, and `djpeg`, which loops until `output_scanline`
//! reaches `output_height`, wrote rows without end.
//!
//! The files are refused at present and not for good: libjpeg-turbo decodes all
//! of them but the shortened ones, which it fills up with a warning.

use std::cell::RefCell;
use std::ffi::{c_int, c_long, c_ulong, c_void};
use std::path::Path;
use std::process::Command;
use std::ptr::addr_of_mut;

use libjpeg_turbo_rs::precision::{compress_12bit, compress_lossless_arbitrary};
use libjpeg_turbo_rs::{Encoder, PixelFormat, Subsampling};
use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg12_read_raw_data, jpeg12_read_scanlines, jpeg16_read_scanlines, jpeg_CreateDecompress,
    jpeg_consume_input, jpeg_destroy_decompress, jpeg_mem_src, jpeg_read_coefficients,
    jpeg_read_header, jpeg_read_raw_data, jpeg_start_decompress, jpeg_start_output, jpeg_std_error,
    JpegDecompressPublic, JpegErrorMgr, JpegSourceMgr,
};

#[path = "../../../tests/helpers/mod.rs"]
mod helpers;

const JPEG_HEADER_OK: c_int = 1;
const JPEG_REACHED_EOI: c_int = 2;
/// `jerror.h`: "Unsupported JPEG data precision %d".
const JERR_BAD_PRECISION: c_int = 16;
/// `jerror.h`: "Premature end of input file".
const JERR_INPUT_EOF: c_int = 44;
/// `jerror.h`: "Requested features are incompatible".
const JERR_NOTIMPL: c_int = 48;

const WIDTH: usize = 40;
const HEIGHT: usize = 32;
/// Rows of a raw-data read: one MCU row of 4:2:0 at most.
const RAW_ROWS: usize = 16;
/// No decoder gives this sample.
const UNTOUCHED: u16 = 0xBEEF;

thread_local! {
    static RAISED: RefCell<Vec<c_int>> = const { RefCell::new(Vec::new()) };
}

/// Notes the code and returns. The shim lets a handler return, so a test sees
/// what the function itself returns after it.
unsafe extern "C" fn noting_error_exit(cinfo: *mut c_void) {
    // SAFETY: `err` is the first field of every classic object.
    let code: c_int = unsafe {
        let err: *mut JpegErrorMgr = cinfo.cast::<*mut JpegErrorMgr>().read();
        (*err).msg_code
    };
    RAISED.with(|raised| raised.borrow_mut().push(code));
}

fn raised() -> Vec<c_int> {
    RAISED.with(|raised| std::mem::take(&mut *raised.borrow_mut()))
}

/// A source that hands out `data[..arrived]` and is suspended behind it.
#[repr(C)]
struct ArrivingSource {
    manager: JpegSourceMgr,
    data: Vec<u8>,
    served: usize,
    arrived: usize,
}

unsafe extern "C" fn nothing(_cinfo: *mut c_void) {}

unsafe extern "C" fn fill_with_what_has_arrived(cinfo: *mut c_void) -> c_int {
    // SAFETY: `src` is the `ArrivingSource` that `Image::new` installed.
    unsafe {
        let source: *mut ArrivingSource = (*cinfo.cast::<JpegDecompressPublic>())
            .src
            .cast::<ArrivingSource>();
        let (from, to): (usize, usize) = ((*source).served, (*source).arrived);
        if from == to {
            return 0;
        }
        (*source).manager.next_input_byte = (*addr_of_mut!((*source).data)).as_ptr().add(from);
        (*source).manager.bytes_in_buffer = to - from;
        (*source).served = to;
    }
    1
}

unsafe extern "C" fn skip_what_has_arrived(cinfo: *mut c_void, bytes: c_long) {
    // SAFETY: as in `fill_with_what_has_arrived`.
    unsafe {
        let source: *mut ArrivingSource = (*cinfo.cast::<JpegDecompressPublic>())
            .src
            .cast::<ArrivingSource>();
        let step: usize = (bytes.max(0) as usize).min((*source).manager.bytes_in_buffer);
        (*source).manager.next_input_byte = (*source).manager.next_input_byte.add(step);
        (*source).manager.bytes_in_buffer -= step;
    }
}

/// How an image is read.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Read {
    Rows12,
    Rows16,
    Raw8,
    Raw12,
    Coefficients,
}

/// A decompressor behind its header, with everything it points at. These come
/// from `Box::into_raw`: the library keeps pointers to them, which would end
/// with a move of the box.
struct Image {
    cinfo: *mut JpegDecompressPublic,
    errors: *mut JpegErrorMgr,
    source: *mut ArrivingSource,
}

impl Image {
    /// `arrived` bytes of the file have arrived. `None` gives the whole file
    /// through `jpeg_mem_src`, which is never suspended.
    fn new(file: &[u8], arrived: Option<usize>, read: Read) -> Self {
        // SAFETY: plain C structures, for which all bytes zero is a value, and
        // the documented calls in their order.
        unsafe {
            let mut source: ArrivingSource = ArrivingSource {
                manager: std::mem::zeroed(),
                data: file.to_vec(),
                served: 0,
                arrived: arrived.unwrap_or(file.len()),
            };
            source.manager.init_source = Some(nothing);
            source.manager.fill_input_buffer = Some(fill_with_what_has_arrived);
            source.manager.skip_input_data = Some(skip_what_has_arrived);
            source.manager.term_source = Some(nothing);
            let image: Image = Image {
                cinfo: Box::into_raw(Box::new(std::mem::zeroed())),
                errors: Box::into_raw(Box::new(std::mem::zeroed())),
                source: Box::into_raw(Box::new(source)),
            };
            let (cinfo, object): (*mut JpegDecompressPublic, *mut c_void) =
                (image.cinfo, image.object());
            (*cinfo).err = jpeg_std_error(image.errors);
            (*image.errors).error_exit = Some(noting_error_exit);
            jpeg_CreateDecompress(object, 80, std::mem::size_of::<JpegDecompressPublic>());
            if arrived.is_some() {
                (*cinfo).src = image.source.cast();
            } else {
                image.read_from_memory();
            }
            assert_eq!(jpeg_read_header(object, 1), JPEG_HEADER_OK);
            (*cinfo).raw_data_out = c_int::from(matches!(read, Read::Raw8 | Read::Raw12));
            // The reads of an arriving image come before its end only here.
            (*cinfo).buffered_image = c_int::from(arrived.is_some());
            image
        }
    }

    /// The application gives another file instead of the one it started.
    fn replace_source(&mut self, file: &[u8]) {
        // SAFETY: `self` owns the source, and no reference to it is alive.
        unsafe { (*self.source).data = file.to_vec() };
        self.read_from_memory();
    }

    fn read_from_memory(&self) {
        // SAFETY: the source keeps the bytes as long as the decompressor.
        unsafe {
            let data: &Vec<u8> = &*addr_of_mut!((*self.source).data);
            jpeg_mem_src(self.object(), data.as_ptr(), data.len() as c_ulong);
        }
    }

    fn object(&self) -> *mut c_void {
        self.cinfo.cast()
    }

    fn start(&mut self, read: Read) {
        if read != Read::Coefficients {
            // SAFETY: a live decompressor behind its header.
            assert_eq!(unsafe { jpeg_start_decompress(self.object()) }, 1);
        }
    }

    /// One read. Gives the number of rows, or 1 for the coefficients, and the
    /// first row of the first component.
    fn read(&mut self, read: Read) -> (u32, Vec<u16>) {
        let samples: usize = WIDTH.next_multiple_of(16) * 4;
        let mut memory: Vec<u16> = vec![UNTOUCHED; samples * RAW_ROWS * 3];
        let mut rows: Vec<*mut u16> = memory.chunks_mut(samples).map(|r| r.as_mut_ptr()).collect();
        let mut planes: Vec<*mut *mut u16> =
            rows.chunks_mut(RAW_ROWS).map(|p| p.as_mut_ptr()).collect();
        let object: *mut c_void = self.object();
        // SAFETY: a live decompressor. Every row has room for four samples of
        // two bytes for each pixel, and every plane for one MCU row.
        let given: u32 = unsafe {
            match read {
                Read::Rows12 => jpeg12_read_scanlines(object, rows.as_mut_ptr().cast(), 1),
                Read::Rows16 => jpeg16_read_scanlines(object, rows.as_mut_ptr(), 1),
                Read::Raw8 => {
                    jpeg_read_raw_data(object, planes.as_mut_ptr().cast(), RAW_ROWS as u32)
                }
                Read::Raw12 => {
                    jpeg12_read_raw_data(object, planes.as_mut_ptr().cast(), RAW_ROWS as u32)
                }
                Read::Coefficients => u32::from(!jpeg_read_coefficients(object).is_null()),
            }
        };
        (given, memory[..samples].to_vec())
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        // SAFETY: made in `new` and destroyed once.
        unsafe {
            jpeg_destroy_decompress(self.object());
            drop(Box::from_raw(self.cinfo));
            drop(Box::from_raw(self.errors));
            drop(Box::from_raw(self.source));
        }
    }
}

fn pattern(components: usize, mask: usize) -> Vec<u16> {
    (0..WIDTH * HEIGHT * components)
        .map(|i: usize| ((i * 97 + i / WIDTH * 31) & mask) as u16)
        .collect()
}

fn lossy12() -> Vec<u8> {
    let pixels: Vec<i16> = pattern(3, 4095).iter().map(|&s: &u16| s as i16).collect();
    compress_12bit(&pixels, WIDTH, HEIGHT, 3, 90, Subsampling::S444).expect("12-bit file")
}

fn lossy8() -> Vec<u8> {
    file8(false)
}

fn file8(progressive: bool) -> Vec<u8> {
    let pixels: Vec<u8> = pattern(3, 255).iter().map(|&s: &u16| s as u8).collect();
    Encoder::new(&pixels, WIDTH, HEIGHT, PixelFormat::Rgb)
        .subsampling(Subsampling::S420)
        .progressive(progressive)
        .encode()
        .expect("8-bit file")
}

fn lossless(bits: u8) -> Vec<u8> {
    let pixels: Vec<u16> = pattern(3, (1 << bits) - 1);
    compress_lossless_arbitrary(&pixels, WIDTH, HEIGHT, 3, bits, 1, 0).expect("lossless file")
}

/// The first half of the file: a whole header and a part of its scan.
fn cut_off(file: &[u8]) -> Vec<u8> {
    assert!(behind_first_sos(file) < file.len() / 2);
    file[..file.len() / 2].to_vec()
}

/// Where the coded data of the first scan begin.
fn behind_first_sos(file: &[u8]) -> usize {
    let mut at: usize = 2;
    loop {
        let end: usize = at + 2 + usize::from(u16::from_be_bytes([file[at + 2], file[at + 3]]));
        if file[at + 1] == 0xDA {
            return end;
        }
        at = end;
    }
}

/// Three scans of one component each, 12 bits.
fn three_scans12() -> Vec<u8> {
    let path: std::path::PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/inputs/p4199_noninterleaved12_16x16_444.jpg");
    std::fs::read(path).expect("fixture")
}

#[track_caller]
fn assert_refused(label: &str, file: &[u8], read: Read, code: c_int) {
    let mut image: Image = Image::new(file, None, read);
    image.start(read);
    assert_read_is_refused(label, &mut image, read, code);
}

#[track_caller]
fn assert_read_is_refused(label: &str, image: &mut Image, read: Read, code: c_int) {
    assert_eq!(raised(), [], "{label}: accepted by the start");
    let (given, row): (u32, Vec<u16>) = image.read(read);
    assert_eq!((given, raised()), (0, vec![code]), "{label}, {read:?}");
    assert!(
        row.iter().all(|&sample: &u16| sample == UNTOUCHED),
        "{label}, {read:?}: a refused read writes no sample"
    );
    // SAFETY: a live decompressor.
    let scanline: u32 = unsafe { (*image.cinfo).output_scanline };
    assert_eq!(scanline, 0, "{label}, {read:?}");
}

#[test]
fn a_refused_file_raises_in_the_scanline_reads() {
    let (cut, scans): (Vec<u8>, Vec<u8>) = (cut_off(&lossy12()), three_scans12());
    assert_refused("three scans", &scans, Read::Rows12, JERR_NOTIMPL);
    assert_refused("cut off", &cut, Read::Rows12, JERR_INPUT_EOF);
    assert_refused(
        "lossless, 10 bits",
        &lossless(10),
        Read::Rows12,
        JERR_NOTIMPL,
    );
    assert_refused(
        "lossless, 12 bits",
        &lossless(12),
        Read::Rows12,
        JERR_NOTIMPL,
    );
    assert_refused(
        "lossless, 15 bits",
        &lossless(15),
        Read::Rows16,
        JERR_NOTIMPL,
    );
    let cut: Vec<u8> = cut_off(&lossless(16));
    assert_refused("lossless, cut off", &cut, Read::Rows16, JERR_INPUT_EOF);
}

/// The two codings of 12-bit files that only `cjpeg` writes here.
#[test]
fn a_progressive_or_arithmetic_twelve_bit_file_raises() {
    let Some(cjpeg) = helpers::optional_c_tool("cjpeg") else {
        return;
    };
    let mut ppm: Vec<u8> = format!("P6\n{WIDTH} {HEIGHT}\n4095\n").into_bytes();
    ppm.extend(pattern(3, 4095).iter().flat_map(|s: &u16| s.to_be_bytes()));
    let input: helpers::TempFile = helpers::TempFile::new("p4_300.ppm");
    input.write_bytes(&ppm);
    // Without its last scans the progressive file is refused for that.
    for (coding, cut_off_code) in [
        ("-progressive", JERR_INPUT_EOF),
        ("-arithmetic", JERR_NOTIMPL),
    ] {
        let output: std::process::Output = Command::new(&cjpeg)
            .args(["-precision", "12", coding])
            .arg(input.path())
            .output()
            .expect("run cjpeg");
        assert!(output.status.success(), "cjpeg {coding}: {output:?}");
        assert_refused(coding, &output.stdout, Read::Rows12, JERR_NOTIMPL);
        assert_refused(coding, &output.stdout, Read::Raw12, JERR_NOTIMPL);
        let cut: Vec<u8> = cut_off(&output.stdout);
        assert_refused(coding, &cut, Read::Rows12, cut_off_code);
    }
}

/// `jpeg_read_header` reads the header of such a file (P4-379). The start
/// decodes a file of 8 bits, so it says what is missing.
#[test]
fn a_cut_off_file_of_several_scans_raises_at_its_start() {
    let file: Vec<u8> = file8(true);
    for size in [behind_first_sos(&file), file.len() / 2, file.len() - 2] {
        let image: Image = Image::new(&file[..size], None, Read::Rows12);
        // SAFETY: a live decompressor behind its header.
        let started: c_int = unsafe { jpeg_start_decompress(image.object()) };
        assert_eq!((started, raised()), (0, vec![JERR_INPUT_EOF]), "{size}");
    }
}

#[test]
fn a_refused_file_raises_in_the_raw_data_reads() {
    assert_refused("cut off", &cut_off(&lossy12()), Read::Raw12, JERR_INPUT_EOF);
    assert_refused("three scans", &three_scans12(), Read::Raw12, JERR_NOTIMPL);
    assert_refused("12 bits", &lossy12(), Read::Raw8, JERR_BAD_PRECISION);

    // The start decodes a file of 8 bits, so a refused one gets this far only
    // when the application puts it in the place of a good one.
    let mut image: Image = Image::new(&lossy8(), None, Read::Raw8);
    image.start(Read::Raw8);
    image.replace_source(&cut_off(&lossy8()));
    assert_read_is_refused("replaced", &mut image, Read::Raw8, JERR_INPUT_EOF);
}

#[test]
fn a_refused_file_raises_in_the_coefficient_read() {
    for file in [lossy8(), file8(true), lossy12()] {
        assert_refused(
            "cut off",
            &cut_off(&file),
            Read::Coefficients,
            JERR_INPUT_EOF,
        );
    }
}

/// 0 and NULL still say "suspended" while a source is arriving, and the same
/// call works when the rest is there.
#[test]
fn a_suspended_source_raises_nothing() {
    for (read, file) in [
        (Read::Rows12, lossy12()),
        (Read::Rows16, lossless(16)),
        (Read::Raw8, lossy8()),
        (Read::Raw12, lossy12()),
        (Read::Coefficients, lossy8()),
    ] {
        let header: usize = behind_first_sos(&file);
        for arrived in [header, (header + file.len()) / 2, file.len() - 2] {
            let mut image: Image = Image::new(&file, Some(arrived), read);
            image.start(read);
            let (given, row): (u32, Vec<u16>) = image.read(read);
            assert_eq!((given, raised()), (0, vec![]), "{read:?}, {arrived} bytes");
            assert!(row.iter().all(|&sample: &u16| sample == UNTOUCHED));

            // SAFETY: the source of a live decompressor, between two calls.
            unsafe { (*image.source).arrived = file.len() };
            if read != Read::Coefficients {
                // SAFETY: a live decompressor of a buffered image.
                while unsafe { jpeg_consume_input(image.object()) } != JPEG_REACHED_EOI {}
                // SAFETY: as above.
                assert_eq!(unsafe { jpeg_start_output(image.object(), 1) }, 1);
            }
            let (given, row): (u32, Vec<u16>) = image.read(read);
            assert!(given > 0, "{read:?}, {arrived} bytes: the rest has arrived");
            assert_eq!(raised(), [], "{read:?}, {arrived} bytes");
            let written: bool = row.iter().any(|&sample: &u16| sample != UNTOUCHED);
            assert_eq!(written, read != Read::Coefficients, "{read:?}");
        }
    }
}

//! P4-364: `cinfo->comp_info` of a compressor has the room that `jcparam.c`
//! gives it.
//!
//! `jpeg_set_defaults` allocates `MAX_COMPONENTS` (10) entries once, in the
//! permanent pool, whatever the colour space (`jcparam.c:192-199`), and
//! applications count on it: ImageMagick writes the sampling factors of all
//! ten. This crate had room for four, so those writes went past the block.
//!
//! What a write past a block hits depends on the heap, so no test here waits
//! for the damage. The allocator of this process knows the size of every live
//! block. A test asks it for the room behind the published pointer before it
//! writes to an entry, which decides the matter whatever the heap looks like,
//! and at the end it asks whether any block was written past its end.
//!
//! `examples/component_array_oracle.c` makes the same writes with stock
//! libjpeg-turbo and with this crate's library, and covers the arrays that an
//! application brings itself.

use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::os::raw::c_ulong;

use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg_CreateCompress, jpeg_CreateDecompress, jpeg_abort_compress, jpeg_copy_critical_parameters,
    jpeg_destroy_compress, jpeg_destroy_decompress, jpeg_finish_compress, jpeg_mem_dest,
    jpeg_mem_src, jpeg_read_coefficients, jpeg_read_header, jpeg_set_colorspace, jpeg_set_defaults,
    jpeg_start_compress, jpeg_std_error, jpeg_suppress_tables, jpeg_write_coefficients,
    jpeg_write_raw_data, jpeg_write_scanlines, JpegComponentInfoPublic, JpegCompressPublic,
    JpegDecompressPublic, JpegErrorMgr,
};

#[path = "support/cdylib.rs"]
#[cfg(unix)]
mod cdylib;
#[path = "support/fenced_alloc.rs"]
mod fenced_alloc;
#[cfg(unix)]
mod helpers;

#[global_allocator]
static GLOBAL: fenced_alloc::FencedAllocator = fenced_alloc::FencedAllocator;

/// `jmorecfg.h`.
const MAX_COMPONENTS: usize = 10;
const JPEG_LIB_VERSION: c_int = 80;
const JCS_UNKNOWN: c_int = 0;
const JCS_GRAYSCALE: c_int = 1;
const JCS_RGB: c_int = 2;
const JCS_YCBCR: c_int = 3;
const JCS_CMYK: c_int = 4;
const JCS_YCCK: c_int = 5;
const JCS_EXT_RGBX: c_int = 7;

const WIDTH: usize = 48;
const HEIGHT: usize = 32;
const DCTSIZE: usize = 8;

extern "C" {
    fn free(ptr: *mut c_void);
}

thread_local! {
    static RAISED: Cell<Option<c_int>> = const { Cell::new(None) };
}

/// Record the code and return. A raise no test expects then fails an assertion.
unsafe extern "C" fn recording_error_exit(cinfo: *mut c_void) {
    // SAFETY: `err` is the first field of either object.
    unsafe {
        let err: *mut JpegErrorMgr = (cinfo as *const *mut JpegErrorMgr).read();
        let code: c_int = (*err).msg_code;
        RAISED.with(|raised: &Cell<Option<c_int>>| raised.set(raised.get().or(Some(code))));
    }
}

unsafe extern "C" fn quiet_output_message(_cinfo: *mut c_void) {}

fn assert_nothing_raised(step: &str) {
    let raised: Option<c_int> = RAISED.with(|raised: &Cell<Option<c_int>>| raised.replace(None));
    assert_eq!(raised, None, "{step} raised");
}

/// A block a C program would have: allocated once, freed at the end, reached
/// only through its pointer.
struct Owned<T>(*mut T);

impl<T> Owned<T> {
    fn zeroed() -> Self {
        // SAFETY: only used for the C structs below, where zero is valid.
        Self(Box::into_raw(Box::new(unsafe { std::mem::zeroed() })))
    }
}

impl<T> Drop for Owned<T> {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `Box::into_raw` and is freed once.
        drop(unsafe { Box::from_raw(self.0) });
    }
}

fn new_error_mgr() -> Owned<JpegErrorMgr> {
    let err: Owned<JpegErrorMgr> = Owned::zeroed();
    // SAFETY: `err` is a live zeroed manager.
    unsafe {
        jpeg_std_error(err.0);
        (*err.0).error_exit = Some(recording_error_exit);
        (*err.0).output_message = Some(quiet_output_message);
    }
    err
}

/// When an application writes to the entries that no component uses.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Writes {
    Never,
    BeforeSetColorspace,
    AfterSetColorspace,
}

#[derive(Clone, Copy, Debug)]
enum Image {
    Scanlines,
    RawData,
    Coefficients,
}

/// One compressor and the array it published first.
struct Compressor {
    cinfo: Owned<JpegCompressPublic>,
    _err: Owned<JpegErrorMgr>,
    array: *mut JpegComponentInfoPublic,
}

impl Compressor {
    fn new() -> Self {
        let err: Owned<JpegErrorMgr> = new_error_mgr();
        let cinfo: Owned<JpegCompressPublic> = Owned::zeroed();
        // SAFETY: `cinfo` is a zeroed v8 struct with `err` set first.
        unsafe {
            (*cinfo.0).err = err.0;
            jpeg_CreateCompress(
                cinfo.0.cast(),
                JPEG_LIB_VERSION,
                std::mem::size_of::<JpegCompressPublic>(),
            );
        }
        assert_nothing_raised("jpeg_CreateCompress");
        Self {
            cinfo,
            _err: err,
            array: std::ptr::null_mut(),
        }
    }

    fn cv(&self) -> *mut c_void {
        self.cinfo.0.cast()
    }

    /// The published array: where the first call put it, with the room that C
    /// gives it.
    fn array(&mut self) -> *mut JpegComponentInfoPublic {
        // SAFETY: `cinfo` is live; this is the read a C caller makes.
        let published: *mut JpegComponentInfoPublic = unsafe { (*self.cinfo.0).comp_info };
        if self.array.is_null() {
            self.array = published;
        }
        assert_eq!(published, self.array, "the array moved");
        let entries: usize =
            fenced_alloc::room_behind(published) / std::mem::size_of::<JpegComponentInfoPublic>();
        assert!(
            entries >= MAX_COMPONENTS,
            "the array has room for {entries} entries, jcparam.c allocates {MAX_COMPONENTS}"
        );
        published
    }

    /// Give the entries behind the components values that would change the file
    /// if anything took them for components. 4x4 is the largest sampling.
    fn write_unused_entries(&mut self) {
        let array: *mut JpegComponentInfoPublic = self.array();
        // SAFETY: `array` has just checked the room.
        unsafe {
            for i in (*self.cinfo.0).num_components as usize..MAX_COMPONENTS {
                let entry: *mut JpegComponentInfoPublic = array.add(i);
                (*entry).component_id = 200 + i as c_int;
                (*entry).h_samp_factor = 4;
                (*entry).v_samp_factor = 4;
                (*entry).quant_tbl_no = 3;
                (*entry).dc_tbl_no = 3;
                (*entry).ac_tbl_no = 3;
            }
        }
    }

    fn describe(&mut self, in_color_space: c_int, input_components: usize) {
        // SAFETY: `cinfo` is live and between images.
        unsafe {
            let cinfo: *mut JpegCompressPublic = self.cinfo.0;
            (*cinfo).image_width = WIDTH as u32;
            (*cinfo).image_height = HEIGHT as u32;
            (*cinfo).input_components = input_components as c_int;
            (*cinfo).in_color_space = in_color_space;
        }
    }

    /// One 4:2:2 image. `aborted` stops it before the last row.
    fn image(&mut self, how: Image, writes: Writes, aborted: bool) -> Vec<u8> {
        let mut buffer: *mut u8 = std::ptr::null_mut();
        let mut size: c_ulong = 0;
        // SAFETY: a C caller's sequence on a live compressor. `buffer`, `size`
        // and the source outlive the calls that use them.
        unsafe {
            jpeg_mem_dest(self.cv(), &mut buffer, &mut size);
            let source: Option<Source> = match how {
                Image::Coefficients => Some(Source::open()),
                Image::Scanlines | Image::RawData => None,
            };
            if let Some(source) = &source {
                jpeg_copy_critical_parameters(source.cinfo.0.cast(), self.cv());
                if writes != Writes::Never {
                    self.write_unused_entries();
                }
                jpeg_write_coefficients(self.cv(), source.arrays);
            } else {
                self.describe(JCS_RGB, 3);
                jpeg_set_defaults(self.cv());
                if writes == Writes::BeforeSetColorspace {
                    self.write_unused_entries();
                }
                jpeg_set_colorspace(self.cv(), JCS_YCBCR);
                if writes == Writes::AfterSetColorspace {
                    self.write_unused_entries();
                }
                let luma: *mut JpegComponentInfoPublic = self.array();
                (*luma).h_samp_factor = 2;
                (*luma).v_samp_factor = 1;
                (*self.cinfo.0).raw_data_in = matches!(how, Image::RawData) as c_int;
                jpeg_start_compress(self.cv(), 1);
                self.write_rows(aborted);
            }
            if aborted {
                jpeg_abort_compress(self.cv());
            } else {
                jpeg_finish_compress(self.cv());
            }
            assert_nothing_raised("the image");
            self.array();
            let file: Vec<u8> = if aborted {
                Vec::new()
            } else {
                std::slice::from_raw_parts(buffer, size as usize).to_vec()
            };
            free(buffer.cast());
            file
        }
    }

    unsafe fn write_rows(&mut self, aborted: bool) {
        let cinfo: *mut JpegCompressPublic = self.cinfo.0;
        let mut samples: Vec<u8> = (0..WIDTH * HEIGHT * 3)
            .map(|i: usize| (i * 7 + i / (WIDTH * 3) * 13 + i % 17) as u8)
            .collect();
        let rows: usize = if aborted { HEIGHT / 2 } else { HEIGHT };
        // SAFETY: every row pointer below points at `WIDTH` samples or more.
        unsafe {
            loop {
                let y: usize = (*cinfo).next_scanline as usize;
                if y >= rows {
                    break;
                }
                if (*cinfo).raw_data_in == 0 {
                    let mut row: *mut u8 = samples.as_mut_ptr().add(y * WIDTH * 3);
                    jpeg_write_scanlines(self.cinfo.0.cast(), &mut row, 1);
                } else {
                    let mut plane: [[*mut u8; DCTSIZE]; 3] = [[std::ptr::null_mut(); DCTSIZE]; 3];
                    for (component, rows) in plane.iter_mut().enumerate() {
                        for (line, row) in rows.iter_mut().enumerate() {
                            let at: usize = (component * HEIGHT + y + line) * WIDTH;
                            *row = samples.as_mut_ptr().add(at);
                        }
                    }
                    let mut planes: [*mut *mut u8; 3] =
                        plane.each_mut().map(|rows| rows.as_mut_ptr());
                    jpeg_write_raw_data(self.cinfo.0.cast(), planes.as_mut_ptr(), DCTSIZE as u32);
                }
                assert!((*cinfo).next_scanline as usize > y, "row {y} was not taken");
            }
        }
    }
}

impl Drop for Compressor {
    fn drop(&mut self) {
        // SAFETY: created in `new`, destroyed once.
        unsafe { jpeg_destroy_compress(self.cv()) };
    }
}

/// A file whose coefficients can be copied.
struct Source {
    cinfo: Owned<JpegDecompressPublic>,
    _err: Owned<JpegErrorMgr>,
    _file: Vec<u8>,
    arrays: *mut c_void,
}

impl Source {
    fn open() -> Self {
        let file: Vec<u8> = Compressor::new().image(Image::Scanlines, Writes::Never, false);
        let err: Owned<JpegErrorMgr> = new_error_mgr();
        let cinfo: Owned<JpegDecompressPublic> = Owned::zeroed();
        // SAFETY: as in `Compressor::new`; `file` lives as long as `cinfo`.
        let arrays: *mut c_void = unsafe {
            (*cinfo.0).err = err.0;
            jpeg_CreateDecompress(
                cinfo.0.cast(),
                JPEG_LIB_VERSION,
                std::mem::size_of::<JpegDecompressPublic>(),
            );
            jpeg_mem_src(cinfo.0.cast(), file.as_ptr(), file.len() as c_ulong);
            jpeg_read_header(cinfo.0.cast(), 1);
            jpeg_read_coefficients(cinfo.0.cast())
        };
        assert_nothing_raised("reading the coefficients");
        Self {
            cinfo,
            _err: err,
            _file: file,
            arrays,
        }
    }
}

impl Drop for Source {
    fn drop(&mut self) {
        // SAFETY: created in `open`, destroyed once.
        unsafe { jpeg_destroy_decompress(self.cinfo.0.cast()) };
    }
}

/// The room, the address and the contents of the array in every colour space,
/// one after the other in one compressor.
#[test]
fn the_component_array_has_room_for_max_components_in_every_colour_space() {
    let mut compressor: Compressor = Compressor::new();
    for (in_color_space, input_components) in [
        (JCS_GRAYSCALE, 1),
        (JCS_CMYK, 4),
        (JCS_RGB, 3),
        (JCS_YCBCR, 3),
        (JCS_YCCK, 4),
        (JCS_EXT_RGBX, 4),
        (JCS_UNKNOWN, 3),
    ] {
        compressor.describe(in_color_space, input_components);
        // SAFETY: `compressor` is live and between images.
        unsafe { jpeg_set_defaults(compressor.cv()) };
        compressor.array();
        for jpeg_color_space in [
            JCS_GRAYSCALE,
            JCS_RGB,
            JCS_YCBCR,
            JCS_CMYK,
            JCS_YCCK,
            JCS_UNKNOWN,
        ] {
            // SAFETY: as above.
            unsafe { jpeg_set_colorspace(compressor.cv(), jpeg_color_space) };
            compressor.array();
            assert_nothing_raised("jpeg_set_colorspace");
        }
    }
    assert_eq!(fenced_alloc::broken_fences(), 0);
}

/// C does not say what is in an entry that no component uses. Here it is not
/// what the block held before, which could be anything the process freed.
#[test]
fn every_entry_is_initialised() {
    let mut compressor: Compressor = Compressor::new();
    compressor.describe(JCS_GRAYSCALE, 1);
    // SAFETY: `compressor` is live and between images.
    unsafe { jpeg_set_defaults(compressor.cv()) };
    let array: *mut JpegComponentInfoPublic = compressor.array();
    // The entry ends with two pointers, so it has no bytes after its fields.
    let padding: c_int = c_int::from_ne_bytes([fenced_alloc::FILL; 4]);
    for i in 0..MAX_COMPONENTS {
        // SAFETY: `array` has checked the room for `i`.
        let entry: &JpegComponentInfoPublic = unsafe { &*array.add(i) };
        for (field, value) in [
            ("component_id", entry.component_id),
            ("component_index", entry.component_index),
            ("h_samp_factor", entry.h_samp_factor),
            ("v_samp_factor", entry.v_samp_factor),
            ("quant_tbl_no", entry.quant_tbl_no),
            ("dc_tbl_no", entry.dc_tbl_no),
            ("ac_tbl_no", entry.ac_tbl_no),
            ("width_in_blocks", entry.width_in_blocks as c_int),
            ("height_in_blocks", entry.height_in_blocks as c_int),
            ("DCT_h_scaled_size", entry.dct_h_scaled_size),
            ("DCT_v_scaled_size", entry.dct_v_scaled_size),
            ("downsampled_width", entry.downsampled_width as c_int),
            ("downsampled_height", entry.downsampled_height as c_int),
            ("component_needed", entry.component_needed),
            ("MCU_width", entry.mcu_width),
            ("MCU_height", entry.mcu_height),
            ("MCU_blocks", entry.mcu_blocks),
            ("MCU_sample_width", entry.mcu_sample_width),
            ("last_col_width", entry.last_col_width),
            ("last_row_height", entry.last_row_height),
        ] {
            assert_ne!(value, padding, "entry {i} has no {field}");
        }
        assert!(entry.quant_table.is_null(), "entry {i} has a quant_table");
        assert!(entry.dct_table.is_null(), "entry {i} has a dct_table");
    }
}

/// Two images from one compressor, the first finished or aborted, with and
/// without the writes. The entries behind the components are no part of either.
#[test]
fn writes_to_every_entry_do_not_change_the_file() {
    let first_images: [(Image, bool); 5] = [
        (Image::Scanlines, false),
        (Image::Scanlines, true),
        (Image::RawData, false),
        (Image::RawData, true),
        (Image::Coefficients, false),
    ];
    let mut files: usize = 0;
    for (first, aborted) in first_images {
        for second in [Image::Scanlines, Image::RawData, Image::Coefficients] {
            let pair = |writes: Writes| -> [Vec<u8>; 2] {
                let mut compressor: Compressor = Compressor::new();
                [
                    compressor.image(first, writes, aborted),
                    compressor.image(second, writes, false),
                ]
            };
            let expected: [Vec<u8>; 2] = pair(Writes::Never);
            assert_eq!(expected[0].is_empty(), aborted);
            assert!(expected[1].starts_with(&[0xFF, 0xD8]), "no file");
            for writes in [Writes::BeforeSetColorspace, Writes::AfterSetColorspace] {
                assert!(
                    pair(writes) == expected,
                    "{first:?} (aborted: {aborted}) then {second:?}: {writes:?} changed a file"
                );
                files += 2;
            }
        }
    }
    assert_eq!(files, 60);
    assert_eq!(fenced_alloc::broken_fences(), 0);
}

/// `jpeg_suppress_tables` walks the tables, not the components, and leaves the
/// array alone (`jcapimin.c:151-169`).
#[test]
fn suppressing_the_tables_keeps_the_component_array() {
    let mut compressor: Compressor = Compressor::new();
    compressor.describe(JCS_RGB, 3);
    // SAFETY: `compressor` is live and between images.
    unsafe {
        jpeg_set_defaults(compressor.cv());
        compressor.write_unused_entries();
        jpeg_suppress_tables(compressor.cv(), 1);
        let array: *mut JpegComponentInfoPublic = compressor.array();
        assert_eq!((*array.add(MAX_COMPONENTS - 1)).component_id, 209);
    }
    assert_eq!(fenced_alloc::broken_fences(), 0);
}

/// The same writes from C, compared with stock libjpeg-turbo: the files, the
/// arrays that an application brings itself, the components of `JCS_UNKNOWN`,
/// the errors for more components than there can be, and the sizes that the
/// start of an image leaves in the array (P4-371).
#[cfg(unix)]
#[test]
fn a_c_program_gets_the_files_and_errors_of_stock_libjpeg() {
    let Some(stock) = helpers::build_classic_oracle("component_array_oracle") else {
        eprintln!(
            "SKIP: no stock v8 libjpeg development install found; the C oracle for P4-364 \
             cannot be built. Set LIBJPEG_TURBO_PREFIX to make this a hard failure."
        );
        return;
    };
    let include_dirs: Vec<std::path::PathBuf> = helpers::find_libjpeg_dev()
        .expect("the install that built the oracle")
        .include_dirs;
    let ours: std::path::PathBuf = helpers::build_against_shim(
        "component_array_oracle",
        &cdylib::cdylib_path(),
        &include_dirs,
    );
    let stock: String = helpers::run_oracle(&stock, &[]);
    let ours: String = helpers::run_against_shim(&ours, &[]);
    assert_eq!(stock.lines().count(), 40, "{stock}");
    assert_eq!(ours, stock);
}

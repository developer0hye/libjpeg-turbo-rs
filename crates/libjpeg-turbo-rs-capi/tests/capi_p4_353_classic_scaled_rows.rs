//! P4-353: the classic 8-bit decompressor serves rows of the size it
//! publishes, for every scale and output colour space, or refuses the request.
//!
//! `libjpeg.txt` has the application size its rows from
//! `jpeg_calc_output_dimensions` or from the fields that
//! `jpeg_start_decompress` leaves: `output_width * output_components` samples,
//! or two bytes to a pixel for `JCS_RGB565`. The shim published the scaled
//! size and then decoded the whole image, as three-byte RGB for every colour
//! space it had no format for, so rows sized before the start were overrun.
//!
//! `examples/classic_scaled_rows_oracle.c` runs the same requests on stock
//! libjpeg.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::{c_int, c_long, c_ulong, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

mod helpers;

use libjpeg_turbo_rs_capi::inner::precision::{compress_12bit, compress_lossless_arbitrary};
use libjpeg_turbo_rs_capi::inner::{decompress_raw, ColorSpace, Encoder, PixelFormat, Subsampling};
use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg12_read_raw_data, jpeg12_read_scanlines, jpeg_CreateDecompress, jpeg_abort_decompress,
    jpeg_calc_output_dimensions, jpeg_consume_input, jpeg_core_output_dimensions,
    jpeg_crop_scanline, jpeg_destroy_decompress, jpeg_finish_decompress, jpeg_finish_output,
    jpeg_has_multiple_scans, jpeg_mem_src, jpeg_read_coefficients, jpeg_read_header,
    jpeg_read_raw_data, jpeg_read_scanlines, jpeg_skip_scanlines, jpeg_start_decompress,
    jpeg_start_output, jpeg_std_error, JpegDecompressPublic, JpegErrorMgr, JpegSourceMgr,
};

const JPEG_HEADER_OK: c_int = 1;
const JPEG_REACHED_EOI: c_int = 2;
const JCS_UNKNOWN: c_int = 0;
const JCS_GRAYSCALE: c_int = 1;
const JCS_RGB: c_int = 2;
const JCS_YCBCR: c_int = 3;
const JCS_YCCK: c_int = 5;
const JCS_EXT_RGB: c_int = 6;
const JCS_EXT_BGRX: c_int = 9;
const JCS_EXT_ARGB: c_int = 15;
const JCS_RGB565: c_int = 16;
const JDITHER_NONE: c_int = 0;
/// `jpegint.h`.
const DSTATE_READY: c_int = 202;
const DSTATE_PRELOAD: c_int = 203;
const DSTATE_SCANNING: c_int = 205;
const DSTATE_RAW_OK: c_int = 206;
/// `jerror.h`, at `JPEG_LIB_VERSION` 80.
const JERR_BAD_PRECISION: c_int = 16;
const JERR_BAD_STATE: c_int = 21;
const JERR_BUFFER_SIZE: c_int = 24;
const JERR_CONVERSION_NOTIMPL: c_int = 28;
const JERR_NOTIMPL: c_int = 48;
const JERR_SOI_DUPLICATE: c_int = 63;

/// What every byte of a row and of the gap behind it holds before a read.
const UNTOUCHED: u8 = 0xA5;
/// Longer than the longest row of a stream at 2/1.
const GAP: usize = 1024;
/// Bytes the suspending source hands out at a time.
const STEP: usize = 100;

thread_local! {
    /// The `msg_code` and the first parameter of the first `error_exit` that
    /// no one has asked about yet.
    static RAISED: Cell<Option<(c_int, c_int)>> = const { Cell::new(None) };
}

/// Records the first error and returns, where a C application jumps out: the
/// entry point itself then has to stop before it writes.
unsafe extern "C" fn recording_error_exit(cinfo: *mut c_void) {
    // SAFETY: the error path reads only the leading `err` pointer and the
    // error manager's message; `msg_parm` is a union whose first member is an
    // array of `int`.
    let error: (c_int, c_int) = unsafe {
        let err: *mut JpegErrorMgr = (cinfo as *const *mut JpegErrorMgr).read();
        (
            std::ptr::addr_of!((*err).msg_code).read(),
            std::ptr::addr_of!((*err).msg_parm)
                .cast::<c_int>()
                .read_unaligned(),
        )
    };
    RAISED.with(|raised| {
        if raised.get().is_none() {
            raised.set(Some(error));
        }
    });
}

fn raised() -> Option<(c_int, c_int)> {
    RAISED.with(|raised| raised.take())
}

/// A source over a complete stream that suspends every [`STEP`] bytes, as the
/// oracle's. `pub_mgr` is first, so `cinfo.src` points at the whole struct.
#[repr(C)]
struct SlowSource {
    pub_mgr: JpegSourceMgr,
    end: *const u8,
    skip: usize,
}

unsafe extern "C" fn no_operation(_cinfo: *mut c_void) {}

unsafe extern "C" fn nothing_yet(_cinfo: *mut c_void) -> c_int {
    0
}

unsafe extern "C" fn skip_input_data(cinfo: *mut c_void, num_bytes: c_long) {
    // SAFETY: called with the decompressor whose `src` is a live `SlowSource`.
    unsafe {
        let src: *mut SlowSource = (*cinfo.cast::<JpegDecompressPublic>()).src.cast();
        let wanted: usize = num_bytes.max(0) as usize;
        let now: usize = wanted.min((*src).pub_mgr.bytes_in_buffer);
        (*src).pub_mgr.next_input_byte = (*src).pub_mgr.next_input_byte.add(now);
        (*src).pub_mgr.bytes_in_buffer -= now;
        (*src).skip += wanted - now;
    }
}

/// More bytes arrive. False when there are none left.
///
/// # Safety
///
/// `src` points at a live source over a live stream.
unsafe fn feed(src: *mut SlowSource) -> bool {
    // SAFETY: per the contract; `next_input_byte` never passes `end`.
    unsafe {
        let buffered: usize = (*src).pub_mgr.bytes_in_buffer;
        let left: usize = (*src).end as usize - (*src).pub_mgr.next_input_byte as usize - buffered;
        let more: usize = left.min(STEP);
        let now: usize = (*src).skip.min(buffered + more);
        (*src).pub_mgr.next_input_byte = (*src).pub_mgr.next_input_byte.add(now);
        (*src).pub_mgr.bytes_in_buffer = buffered + more - now;
        (*src).skip -= now;
        more > 0
    }
}

/// A classic decompressor over a stream in memory.
struct Decompressor {
    cinfo: Box<JpegDecompressPublic>,
    err: Box<JpegErrorMgr>,
    /// What `cinfo.src` points at once [`Self::suspend_over`] has run.
    slow: Option<Box<SlowSource>>,
}

impl Decompressor {
    fn new() -> Self {
        assert_eq!(raised(), None, "an error of the previous request");
        // SAFETY: plain C data, for which all-zero is the state that the
        // setup functions expect to overwrite.
        let mut dec: Self = unsafe {
            Self {
                cinfo: Box::new(std::mem::zeroed()),
                err: Box::new(std::mem::zeroed()),
                slow: None,
            }
        };
        // SAFETY: the documented setup sequence.
        unsafe {
            dec.cinfo.err = jpeg_std_error(&mut *dec.err);
            dec.err.error_exit = Some(recording_error_exit);
            jpeg_CreateDecompress(dec.ptr(), 80, std::mem::size_of::<JpegDecompressPublic>());
        }
        dec
    }

    /// A decompressor that has read the header of `jpeg`.
    fn open(jpeg: &[u8]) -> Self {
        let mut dec: Self = Self::new();
        dec.read_header(jpeg);
        dec
    }

    fn ptr(&mut self) -> *mut c_void {
        (&mut *self.cinfo as *mut JpegDecompressPublic).cast()
    }

    /// The whole of `jpeg` as the source. Every test keeps `jpeg` alive for as
    /// long as it uses the decompressor.
    fn read_from(&mut self, jpeg: &[u8]) {
        // SAFETY: a created decompressor and a live stream.
        unsafe { jpeg_mem_src(self.ptr(), jpeg.as_ptr(), jpeg.len() as c_ulong) };
    }

    /// A source over `jpeg` that suspends.
    fn suspend_over(&mut self, jpeg: &[u8]) {
        let source: &mut SlowSource = self.slow.insert(Box::new(SlowSource {
            pub_mgr: JpegSourceMgr {
                next_input_byte: jpeg.as_ptr(),
                bytes_in_buffer: 0,
                init_source: Some(no_operation),
                fill_input_buffer: Some(nothing_yet),
                skip_input_data: Some(skip_input_data),
                resync_to_restart: None,
                term_source: Some(no_operation),
            },
            end: jpeg.as_ptr_range().end,
            skip: 0,
        }));
        self.cinfo.src = (source as *mut SlowSource).cast();
    }

    /// The header of the next image.
    fn read_header(&mut self, jpeg: &[u8]) {
        self.read_from(jpeg);
        // SAFETY: a created decompressor and a live stream.
        assert_eq!(unsafe { jpeg_read_header(self.ptr(), 1) }, JPEG_HEADER_OK);
        assert_eq!(raised(), None);
    }

    fn calc(&mut self) {
        // SAFETY: a decompressor whose header has been read.
        unsafe { jpeg_calc_output_dimensions(self.ptr()) };
    }

    fn core(&mut self) {
        // SAFETY: a decompressor whose header has been read.
        unsafe { jpeg_core_output_dimensions(self.ptr()) };
    }

    fn start(&mut self) -> bool {
        // SAFETY: a created decompressor.
        unsafe { jpeg_start_decompress(self.ptr()) != 0 }
    }

    /// `(output_width, output_height, output_components)`.
    fn size(&self) -> (usize, usize, usize) {
        (
            self.cinfo.output_width as usize,
            self.cinfo.output_height as usize,
            self.cinfo.output_components as usize,
        )
    }

    /// The application's rows for the size published now.
    fn allocate_rows(&self) -> Rows {
        let (width, height, components): (usize, usize, usize) = self.size();
        let pixel: usize = match self.cinfo.out_color_space {
            JCS_RGB565 => 2,
            _ => components,
        };
        Rows::new(width * pixel, height)
    }

    /// `jpeg_crop_scanline`, without an address for the column if there is no
    /// `x`, and the window it returns.
    fn crop(&mut self, x: Option<usize>, width: usize) -> (usize, usize) {
        let (mut column, mut width): (u32, u32) = (x.unwrap_or(0) as u32, width as u32);
        let address: *mut u32 = match x {
            Some(_) => &mut column,
            None => std::ptr::null_mut(),
        };
        // SAFETY: a live decompressor, and out-parameters that are live or
        // NULL.
        unsafe { jpeg_crop_scanline(self.ptr(), address, &mut width) };
        (column as usize, width as usize)
    }

    fn read(&mut self, rows: &mut Rows, lines: usize) -> usize {
        let first: usize = rows.served;
        assert!(
            first + lines <= rows.pointers.len(),
            "the application has no more rows"
        );
        let pointers: *mut *mut u8 = rows.pointers[first..].as_mut_ptr();
        // SAFETY: `lines` pointers to rows with `GAP` spare bytes behind each.
        let served: u32 = unsafe { jpeg_read_scanlines(self.ptr(), pointers, lines as u32) };
        rows.served += served as usize;
        served as usize
    }

    /// The first row of a 12-bit image.
    fn read_twelve_bit_row(&mut self, row: &mut Rows) -> u32 {
        // SAFETY: one pointer to a row with `GAP` spare bytes behind it.
        unsafe { jpeg12_read_scanlines(self.ptr(), row.pointers.as_mut_ptr().cast(), 1) }
    }

    /// One iMCU row of each component's blocks, as `libjpeg.txt` ("Raw
    /// (downsampled) image data") sizes it. A block is what the header says it
    /// is: one sample in a lossless frame.
    fn allocate_planes(&self) -> [Rows; 3] {
        assert_eq!(self.cinfo.num_components, 3);
        let sample: usize = usize::from(self.cinfo.data_precision == 12) + 1;
        std::array::from_fn(|i: usize| {
            // SAFETY: the header's array of three components.
            let (samples, lines): (usize, c_int) = unsafe {
                let component = self.cinfo.comp_info.add(i);
                (
                    (*component).width_in_blocks as usize * (*component).dct_h_scaled_size as usize,
                    (*component).v_samp_factor * (*component).dct_v_scaled_size,
                )
            };
            Rows::new(samples * sample, lines as usize)
        })
    }

    /// One iMCU row of the component planes, 16 lines of the first.
    fn read_raw(&mut self, planes: &mut [Rows; 3]) -> u32 {
        let mut data: [*mut *mut u8; 3] = planes
            .each_mut()
            .map(|rows: &mut Rows| rows.pointers.as_mut_ptr());
        // SAFETY: the planes of `allocate_planes`, with `GAP` spare bytes
        // behind each row.
        unsafe {
            if self.cinfo.data_precision == 12 {
                jpeg12_read_raw_data(self.ptr(), data.as_mut_ptr().cast(), 16)
            } else {
                jpeg_read_raw_data(self.ptr(), data.as_mut_ptr(), 16)
            }
        }
    }

    /// Reads to the end of the image, one row to a call.
    fn read_all(&mut self, rows: &mut Rows) {
        while self.cinfo.output_scanline < self.cinfo.output_height {
            assert_eq!(self.read(rows, 1), 1);
            assert_eq!(raised(), None);
        }
    }

    fn finish(&mut self) {
        // SAFETY: a decompressor that has served every row.
        assert_eq!(unsafe { jpeg_finish_decompress(self.ptr()) }, 1);
        assert_eq!(raised(), None);
    }
}

impl Drop for Decompressor {
    fn drop(&mut self) {
        // SAFETY: created in `new`, destroyed once.
        unsafe { jpeg_destroy_decompress(self.ptr()) };
    }
}

/// The application's rows: `count` of `row_bytes` bytes, each with a gap
/// behind it that nothing may write to.
struct Rows {
    /// 16-bit elements, so that RGB565 rows are aligned.
    storage: Vec<u16>,
    pointers: Vec<*mut u8>,
    row_bytes: usize,
    served: usize,
}

impl Rows {
    fn new(row_bytes: usize, count: usize) -> Self {
        let pitch: usize = row_bytes.next_multiple_of(2) + GAP;
        let mut storage: Vec<u16> = vec![u16::from_ne_bytes([UNTOUCHED; 2]); pitch * count / 2];
        let base: *mut u8 = storage.as_mut_ptr().cast();
        Self {
            // SAFETY: inside the storage.
            pointers: (0..count)
                .map(|y: usize| unsafe { base.add(y * pitch) })
                .collect(),
            storage,
            row_bytes,
            served: 0,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        self.storage
            .iter()
            .flat_map(|pair: &u16| pair.to_ne_bytes())
            .collect()
    }

    fn pitch(&self) -> usize {
        self.row_bytes.next_multiple_of(2) + GAP
    }

    /// The most bytes written behind a row.
    fn past(&self) -> usize {
        self.bytes()
            .chunks(self.pitch())
            .filter_map(|row: &[u8]| {
                row[self.row_bytes..]
                    .iter()
                    .rposition(|&byte: &u8| byte != UNTOUCHED)
            })
            .max()
            .map_or(0, |last: usize| last + 1)
    }

    fn untouched(&self) -> bool {
        self.bytes().iter().all(|&byte: &u8| byte == UNTOUCHED)
    }

    /// The rows served so far, without the gaps.
    fn image(&self) -> Vec<u8> {
        self.bytes()
            .chunks(self.pitch())
            .take(self.served)
            .flat_map(|row: &[u8]| row[..self.row_bytes].to_vec())
            .collect()
    }
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(14_695_981_039_346_656_037, |hash: u64, &byte: &u8| {
            (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211)
        })
}

struct Stream {
    label: &'static str,
    jpeg: Vec<u8>,
}

/// A deterministic image with texture that stays inside the gamut, so that
/// no conversion of it has to clamp.
fn samples(width: usize, height: usize, components: usize) -> Vec<u8> {
    (0..width * height * components)
        .map(|i: usize| {
            let (x, y) = ((i / components) % width, i / (components * width));
            (70 + (x * 5 + y * 7 + (i % components) * 20 + (x * y) % 11 * 3) % 110) as u8
        })
        .collect()
}

/// The coding processes, samplings and colour spaces of 8-bit files.
fn streams() -> Vec<Stream> {
    type Factors = &'static [(u8, u8)];
    const S444: Factors = &[(1, 1), (1, 1), (1, 1)];
    const S422: Factors = &[(2, 1), (1, 1), (1, 1)];
    const S420: Factors = &[(2, 2), (1, 1), (1, 1)];
    const S440: Factors = &[(1, 2), (1, 1), (1, 1)];
    const S411: Factors = &[(4, 1), (1, 1), (1, 1)];
    const FOUR: Factors = &[(1, 1), (1, 1), (1, 1), (1, 1)];
    let mut streams: Vec<Stream> = Vec::new();
    for (label, width, height, format, coded, factors) in [
        ("gray", 33, 21, PixelFormat::Grayscale, None, &[(1, 1)][..]),
        ("s444", 40, 24, PixelFormat::Rgb, None, S444),
        ("s422", 41, 19, PixelFormat::Rgb, None, S422),
        ("s420", 50, 34, PixelFormat::Rgb, None, S420),
        ("s440", 27, 35, PixelFormat::Rgb, None, S440),
        ("s411", 71, 17, PixelFormat::Rgb, None, S411),
        ("one", 1, 1, PixelFormat::Rgb, None, S420),
        ("rgb", 29, 18, PixelFormat::Rgb, Some(ColorSpace::Rgb), S444),
        (
            "cmyk",
            25,
            18,
            PixelFormat::Cmyk,
            Some(ColorSpace::Cmyk),
            FOUR,
        ),
        (
            "ycck",
            25,
            18,
            PixelFormat::Cmyk,
            Some(ColorSpace::Ycck),
            FOUR,
        ),
        ("progressive", 50, 34, PixelFormat::Rgb, None, S420),
        (
            "lossless_gray",
            23,
            11,
            PixelFormat::Grayscale,
            None,
            &[(1, 1)][..],
        ),
        ("lossless_rgb", 23, 11, PixelFormat::Rgb, None, S444),
    ] {
        let image: Vec<u8> = samples(width, height, format.bytes_per_pixel());
        let mut encoder: Encoder = Encoder::new(&image, width, height, format)
            .quality(90)
            .progressive(label == "progressive");
        if label.starts_with("lossless") {
            encoder = encoder.lossless(true);
        } else {
            encoder = encoder.sampling_factors(factors.to_vec());
        }
        if let Some(space) = coded {
            encoder = encoder.colorspace(space);
        }
        streams.push(Stream {
            label,
            jpeg: encoder.encode().expect(label),
        });
    }
    // The encoder writes CMYK whatever it is asked for, so the transform in
    // the Adobe marker is changed: the same samples are Y, Cb, Cr and K now.
    let ycck: &mut Vec<u8> = &mut streams
        .iter_mut()
        .find(|stream: &&mut Stream| stream.label == "ycck")
        .expect("listed above")
        .jpeg;
    assert_eq!((&ycck[6..11], ycck[17]), (&b"Adobe"[..], 0));
    ycck[17] = 2;
    // The tables of a file without its image, as libtiff stores them.
    let coded: &[u8] = &streams[1].jpeg;
    let mut tables: Vec<u8> = vec![0xFF, 0xD8];
    let mut at: usize = 2;
    while coded[at + 1] != 0xDA {
        let end: usize = at + 2 + usize::from(u16::from_be_bytes([coded[at + 2], coded[at + 3]]));
        if matches!(coded[at + 1], 0xC4 | 0xDB) {
            tables.extend_from_slice(&coded[at..end]);
        }
        at = end;
    }
    tables.extend([0xFF, 0xD9]);
    streams.push(Stream {
        label: "tables",
        jpeg: tables,
    });
    streams.push(Stream {
        label: "two",
        jpeg: include_bytes!("../../../tests/inputs/p4226_two_component_unknown_16x16.jpg")
            .to_vec(),
    });
    streams
}

/// One line of the oracle's `requests`.
#[derive(Clone, Copy)]
struct Request {
    mode: &'static str,
    /// A `J_COLOR_SPACE`, or -1 for the default.
    color_space: c_int,
    num: u32,
    denom: u32,
}

impl Request {
    /// Whether the source suspends.
    fn is_slow(&self) -> bool {
        self.mode.starts_with("slow") || self.mode == "calcwait"
    }

    fn text(&self) -> String {
        format!(
            "{} {} {} {}",
            self.mode, self.color_space, self.num, self.denom
        )
    }
}

/// Every scale and colour space row by row, the other ways to read at a few of
/// them, and the calls out of order.
fn requests() -> Vec<Request> {
    // The sixteen sizes, and terms that select one of them: below 1/8, above
    // 2/1, between two sizes, zeros, and products that wrap at 32 bits.
    let mut scales: Vec<(u32, u32)> = (1..=16).map(|n: u32| (n, 8)).collect();
    scales.extend([
        (1, 16),
        (3, 1),
        (15, 16),
        (0, 1),
        (1, 0),
        (1, 3),
        (2, 3),
        (18, 16),
        (536_870_912, 1_073_741_824),
        (u32::MAX, 1),
    ]);
    let few: [(u32, u32); 5] = [(1, 8), (3, 8), (1, 2), (1, 1), (2, 1)];
    // Every J_COLOR_SPACE, and a value that is none.
    let color_spaces: Vec<c_int> = (-1..=JCS_RGB565).chain([99]).collect();
    let formats: [c_int; 4] = [-1, JCS_GRAYSCALE, JCS_EXT_BGRX, JCS_RGB565];
    let mut requests: Vec<Request> = Vec::new();
    let mut add = |modes: &[&'static str], color_spaces: &[c_int], scales: &[(u32, u32)]| {
        for &mode in modes {
            for &color_space in color_spaces {
                for &(num, denom) in scales {
                    requests.push(Request {
                        mode,
                        color_space,
                        num,
                        denom,
                    });
                }
            }
        }
    };
    add(&["rows"], &color_spaces, &scales);
    add(&["declared"], &[JCS_UNKNOWN], &scales);
    // Stock 3.2.0 overruns its own buffer when it converts several gray rows
    // to RGB565 in one call (fixed in 3.2.1).
    add(&["all"], &formats[..3], &few);
    add(
        &["skip", "buffered", "slow", "slowbuf", "crop"],
        &formats,
        &few,
    );
    add(
        &[
            "raw",
            "quantize",
            "cropwhole",
            "cropnone",
            "cropwide",
            "cropnull",
            "cropearly",
            "croplate",
            "tables",
            "readfirst",
            "startfirst",
            "startagain",
            "startended",
            "startpass",
            "calcfirst",
            "calclate",
            "calcended",
            "calcpass",
            "calcwait",
        ],
        &[-1],
        &[(1, 2), (1, 1)],
    );
    requests
}

/// A request being served, call by call as the oracle's `decompress`.
struct Session {
    dec: Decompressor,
    request: Request,
    /// What the oracle prints behind the request.
    text: String,
    rows: Rows,
    /// What no request may do, whatever stock does.
    violations: Vec<String>,
}

/// The first error has ended the request.
struct Ended;

impl Session {
    fn call(
        &mut self,
        name: &str,
        mut call: impl FnMut(&mut Decompressor, &mut Rows) -> bool,
    ) -> Result<(), Ended> {
        loop {
            let done: bool = call(&mut self.dec, &mut self.rows);
            if let Some((code, parm)) = raised() {
                self.text += &match code {
                    JERR_BAD_STATE => format!("error {code} ({parm}) at {name}"),
                    _ => format!("error {code} at {name}"),
                };
                return Err(Ended);
            }
            if done {
                return Ok(());
            }
            // The call suspended: more bytes arrive before it is tried again.
            let fed: bool = self.request.is_slow()
                // SAFETY: the live source that `suspend_over` made.
                && unsafe { feed(self.dec.cinfo.src.cast()) };
            if !fed {
                self.text += &format!("no error at {name}");
                self.violations
                    .push(format!("{name} failed without an error"));
                return Err(Ended);
            }
        }
    }

    fn start(&mut self) -> Result<(), Ended> {
        if self.request.mode == "calcwait"
            // SAFETY: a decompressor whose header has been read.
            && unsafe { jpeg_has_multiple_scans(self.dec.ptr()) != 0 }
        {
            if self.dec.start() {
                self.violations
                    .push("the start did not wait for the file".to_string());
            } else {
                self.calc()?;
            }
        }
        self.call("jpeg_start_decompress", |dec, _| dec.start())
    }

    fn calc(&mut self) -> Result<(), Ended> {
        self.call("jpeg_calc_output_dimensions", |dec, _| {
            dec.calc();
            true
        })
    }

    /// Rows of the published size, `width` pixels wide.
    fn allocate_rows(&mut self, width: usize, size: (usize, usize, usize)) -> Result<(), Ended> {
        // 2/1 is the largest scale; do not try to allocate anything beyond.
        let c: &JpegDecompressPublic = &self.dec.cinfo;
        if width > 2 * c.image_width as usize || size.1 > 2 * c.image_height as usize {
            self.violations
                .push(format!("no scale makes this image {size:?}"));
            return Err(Ended);
        }
        let pixel: usize = match self.request.color_space {
            JCS_RGB565 => 2,
            _ => size.2,
        };
        self.rows = Rows::new(width * pixel, size.1);
        Ok(())
    }

    /// The window of the `crop` modes, if this is the mode's place for it, and
    /// the width that the call returns.
    fn crop(&mut self, place: &str) -> Result<Option<usize>, Ended> {
        let Some(kind) = self.request.mode.strip_prefix("crop") else {
            return Ok(None);
        };
        let expected: &str = match kind {
            "early" | "late" => kind,
            _ => "",
        };
        if expected != place {
            return Ok(None);
        }
        let whole: usize = self.dec.cinfo.output_width as usize;
        let block: usize = whole * 8 / self.dec.cinfo.image_width as usize;
        let x: usize = match block * self.dec.cinfo.max_h_samp_factor as usize {
            x if x >= whole => 0,
            x => x,
        };
        let asked: (usize, usize) = match kind {
            "whole" => (0, whole),
            "none" => (x, 0),
            "wide" => (x, whole - x + 1),
            _ if x == 0 => (0, whole),
            _ => (x, (whole - x).div_ceil(2)),
        };
        let mut window: (usize, usize) = asked;
        self.call("jpeg_crop_scanline", |dec, _| {
            window = dec.crop((kind != "null").then_some(asked.0), asked.1);
            true
        })?;
        self.text += &format!(
            "window {}+{} of {} ",
            window.0, window.1, self.dec.cinfo.output_width
        );
        Ok(Some(window.1))
    }

    fn serve(&mut self) -> Result<(), Ended> {
        let Request {
            mode,
            color_space,
            num,
            denom,
        } = self.request;
        let buffered: bool = matches!(mode, "buffered" | "slowbuf" | "startpass" | "calcpass");
        let at_once: bool = matches!(mode, "all" | "tables");
        if mode == "startfirst" {
            self.start()?;
        }
        if mode == "calcfirst" {
            self.calc()?;
        }
        self.call("jpeg_read_header", |dec, _| {
            // SAFETY: a created decompressor with a live source.
            unsafe { jpeg_read_header(dec.ptr(), c_int::from(mode != "tables")) != 0 }
        })?;
        let c: &mut JpegDecompressPublic = &mut self.dec.cinfo;
        if color_space >= 0 {
            c.out_color_space = color_space;
        }
        if mode == "declared" {
            c.jpeg_color_space = c.out_color_space;
        }
        c.scale_num = num;
        c.scale_denom = denom;
        if mode != "dither" {
            c.dither_mode = JDITHER_NONE;
        }
        c.buffered_image = c_int::from(buffered);
        c.raw_data_out = c_int::from(mode == "raw");
        c.quantize_colors = c_int::from(mode == "quantize");
        if !at_once {
            self.calc()?;
        }
        let calculated: (usize, usize, usize) = self.dec.size();
        if !at_once {
            self.text += &format!("size {}x{}x{} ", calculated.0, calculated.1, calculated.2);
        }
        self.crop("early")?;
        if mode == "readfirst" {
            self.allocate_rows(calculated.0, calculated)?;
            self.call("jpeg_read_scanlines", |dec, rows| dec.read(rows, 1) != 0)?;
        }
        self.start()?;
        let size: (usize, usize, usize) = self.dec.size();
        if at_once {
            self.text += &format!("size {}x{}x{} ", size.0, size.1, size.2);
        } else if size != calculated {
            self.violations
                .push(format!("the start changed the size to {size:?}"));
        }
        let size: (usize, usize, usize) = if at_once { size } else { calculated };
        let width: usize = self.crop("")?.unwrap_or(size.0);
        self.allocate_rows(width, size)?;
        if buffered {
            self.call("jpeg_consume_input", |dec, _| loop {
                // SAFETY: a started decompressor with a live source.
                match unsafe { jpeg_consume_input(dec.ptr()) } {
                    0 => return false,
                    JPEG_REACHED_EOI => return true,
                    _ => {}
                }
            })?;
            self.call("jpeg_start_output", |dec, _| {
                let scan: c_int = dec.cinfo.input_scan_number;
                // SAFETY: a decompressor in buffered-image mode.
                unsafe { jpeg_start_output(dec.ptr(), scan) != 0 }
            })?;
            if mode == "startpass" {
                self.start()?;
            }
            if mode == "calcpass" {
                self.calc()?;
            }
        }
        while self.dec.cinfo.output_scanline < self.dec.cinfo.output_height {
            if mode == "skip" && self.dec.cinfo.output_scanline == 2 {
                self.call("jpeg_skip_scanlines", |dec, _| {
                    // SAFETY: a started decompressor.
                    unsafe { jpeg_skip_scanlines(dec.ptr(), 5) };
                    true
                })?;
                if self.dec.cinfo.output_scanline >= self.dec.cinfo.output_height {
                    break;
                }
            }
            if self.dec.cinfo.output_scanline == 1 {
                self.crop("late")?;
                if mode == "startagain" {
                    self.start()?;
                }
                if mode == "calclate" {
                    self.calc()?;
                }
            }
            let left: usize = size.1 - self.rows.served;
            if left == 0 {
                self.violations
                    .push("there are more rows than published".to_string());
                break;
            }
            let lines: usize = if at_once { left } else { 1 };
            self.call("jpeg_read_scanlines", |dec, rows| {
                dec.read(rows, lines) != 0
            })?;
        }
        if buffered {
            self.call("jpeg_finish_output", |dec, _| {
                // SAFETY: a decompressor in an output pass.
                unsafe { jpeg_finish_output(dec.ptr()) != 0 }
            })?;
        }
        self.call("jpeg_finish_decompress", |dec, _| {
            // SAFETY: a decompressor that has served every row.
            unsafe { jpeg_finish_decompress(dec.ptr()) != 0 }
        })?;
        if mode == "startended" {
            self.start()?;
        }
        if mode == "calcended" {
            self.calc()?;
        }
        self.text += &format!(
            "rows {} {:016x}",
            self.rows.served,
            fnv1a(&self.rows.image())
        );
        Ok(())
    }
}

/// What the oracle prints for one request on this crate's exports, and what
/// the request did that none may do.
///
/// The application sizes its rows from what is published before the start
/// (after it in the modes `all` and `tables`), and from the width that a crop
/// returns.
fn decompress(jpeg: &[u8], request: Request) -> (String, Vec<String>) {
    let mut session: Session = Session {
        dec: Decompressor::new(),
        request,
        text: String::new(),
        rows: Rows::new(0, 0),
        violations: Vec::new(),
    };
    if request.is_slow() {
        session.dec.suspend_over(jpeg);
    } else {
        session.dec.read_from(jpeg);
    }
    let ended: bool = session.serve().is_err();
    let Session {
        text,
        rows,
        mut violations,
        ..
    } = session;
    if rows.past() > 0 {
        violations.push(format!("{} bytes behind a row", rows.past()));
    }
    if ended && rows.served == 0 && !rows.untouched() {
        violations.push("written, then refused".to_string());
    }
    (text, violations)
}

/// No request writes a byte outside the rows that an application sizes from
/// the published fields, a start leaves the calculated size alone, and a
/// request that is refused before its first row has written nothing.
#[test]
fn nothing_is_written_outside_the_published_rows() {
    let requests: Vec<Request> = requests();
    let mut count: usize = 0;
    let mut kinds: BTreeMap<String, (usize, String)> = BTreeMap::new();
    for stream in streams() {
        for &request in &requests {
            count += 1;
            let (text, violations): (String, Vec<String>) = decompress(&stream.jpeg, request);
            for violation in violations {
                let kind: String = violation
                    .chars()
                    .filter(|c: &char| !c.is_ascii_digit())
                    .collect();
                let example: String =
                    format!("{} {}: {violation}; {text}", stream.label, request.text());
                kinds.entry(kind).or_insert((0, example)).0 += 1;
            }
        }
    }
    assert!(kinds.is_empty(), "of {count} requests: {kinds:#?}");
}

/// What stock libjpeg does with each request of each stream, in the words of
/// [`decompress`], or `None` if there is no install to build the oracle from.
fn stock_answers(streams: &[Stream], requests: &[Request]) -> Option<Vec<String>> {
    // One build for the tests of this file: they run side by side, and the
    // helper compiles to one path in each process.
    static ORACLE: OnceLock<Option<PathBuf>> = OnceLock::new();
    let oracle: &Option<PathBuf> =
        ORACLE.get_or_init(|| helpers::build_classic_oracle("classic_scaled_rows_oracle"));
    let Some(oracle) = oracle else {
        eprintln!(
            "SKIP: no stock v8 libjpeg development install found; the C oracle \
             for P4-353 cannot be built. Set LIBJPEG_TURBO_PREFIX to make this \
             a hard failure."
        );
        return None;
    };
    let workdir: tempfile::TempDir = tempfile::tempdir().expect("create the oracle's directory");
    let mut args: Vec<&str> = vec![workdir.path().to_str().expect("a UTF-8 path")];
    for stream in streams {
        let path: PathBuf = workdir.path().join(format!("{}.jpg", stream.label));
        std::fs::write(path, &stream.jpeg).expect("write a stream");
        args.push(stream.label);
    }
    let lines: String = requests
        .iter()
        .map(|request: &Request| request.text() + "\n")
        .collect();
    std::fs::write(workdir.path().join("requests"), lines).expect("write the requests");
    let stock: String = helpers::run_oracle(oracle, &args);
    assert_eq!(stock.lines().count(), streams.len() * requests.len());
    let mut stock = stock.lines();
    let mut answers: Vec<String> = Vec::new();
    for stream in streams {
        for request in requests {
            let name: String = format!("{} {}: ", stream.label, request.text());
            let answer: &str = stock
                .next()
                .and_then(|line: &str| line.strip_prefix(name.as_str()))
                .expect("the oracle's line for this request");
            answers.push(answer.to_string());
        }
    }
    Some(answers)
}

/// Every request gives the size, the rows and the errors of stock libjpeg, or
/// is one of the differences listed here.
#[test]
fn every_request_does_what_stock_libjpeg_does_or_is_a_known_difference() {
    let (streams, requests): (Vec<Stream>, Vec<Request>) = (streams(), requests());
    let Some(stock) = stock_answers(&streams, &requests) else {
        return;
    };
    let mut stock = stock.iter();
    let mut known: BTreeMap<&str, usize> = BTreeMap::new();
    let mut unknown: Vec<String> = Vec::new();
    for stream in &streams {
        for &request in &requests {
            let name: String = format!("{} {}: ", stream.label, request.text());
            let stock: &str = stock.next().expect("an answer to each request");
            let (ours, _): (String, Vec<String>) = decompress(&stream.jpeg, request);
            if stock == ours {
                continue;
            }
            match known_difference(stream.label, request, stock, &ours) {
                Some(reason) => *known.entry(reason).or_default() += 1,
                None => unknown.push(format!("{name}{ours}; stock: {stock}")),
            }
        }
    }
    assert!(
        unknown.is_empty(),
        "{} differences, the first of them {:#?}",
        unknown.len(),
        &unknown[..unknown.len().min(20)]
    );
    // A count that falls is a difference that is gone, and its line above
    // should go with it.
    let expected: BTreeMap<&str, usize> = BTreeMap::from([
        ("JCS_YCbCr is answered with RGB samples (P4-99)", 338),
        (
            "RGB is served from CMYK, YCCK and lossless grayscale (P4-64)",
            948,
        ),
        ("a frame of two components is refused", 665),
        (
            "chroma at the edges of a crop comes from the whole image (P4-103)",
            24,
        ),
        ("quantize_colors is refused (P4-96)", 22),
        ("raw-data output at another scale is refused (P4-307)", 11),
        ("rows of a lossless frame can be skipped", 20),
        ("the stored YCCK samples are refused (P4-99)", 52),
    ]);
    assert_eq!(known, expected, "{known:#?}");
}

/// `JCS_UNKNOWN` for both colour spaces gives the file's own samples, which
/// for most colour files are not RGB. The start used to rename the output
/// colour space to `JCS_RGB`, and now leaves it as the caller set it, as stock
/// does.
#[test]
fn stored_ycbcr_samples_are_not_called_rgb() {
    let jpeg: Vec<u8> = stream("s420");
    let mut dec: Decompressor = Decompressor::open(&jpeg);
    dec.cinfo.jpeg_color_space = JCS_UNKNOWN;
    dec.cinfo.out_color_space = JCS_UNKNOWN;
    assert!(dec.start());
    assert_eq!(dec.cinfo.out_color_space, JCS_UNKNOWN);
    assert_eq!(dec.cinfo.output_components, 3);
}

/// `JCS_RGB565` is dithered unless the application switches that off, by
/// conversions of its own (`jdcol565.c`), and the requests above do switch it
/// off. With it, the default, the rows have the same size, and nothing is
/// written behind them. The pixels of gray and RGB-coded files are not yet
/// those of stock libjpeg (P4-290).
#[test]
fn a_dithered_rgb565_row_has_the_published_size() {
    let streams: Vec<Stream> = streams();
    let requests: Vec<Request> = [(1, 8), (3, 8), (1, 2), (1, 1), (2, 1)]
        .into_iter()
        .map(|(num, denom): (u32, u32)| Request {
            mode: "dither",
            color_space: JCS_RGB565,
            num,
            denom,
        })
        .collect();
    let stock: Option<Vec<String>> = stock_answers(&streams, &requests);
    let mut other_pixels: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, stream) in streams.iter().enumerate() {
        for (j, &request) in requests.iter().enumerate() {
            let name: String = format!("{} {}", stream.label, request.text());
            let (ours, violations): (String, Vec<String>) = decompress(&stream.jpeg, request);
            assert!(violations.is_empty(), "{name}: {violations:?}");
            let Some(stock) = &stock else {
                continue;
            };
            let stock: &str = &stock[i * requests.len() + j];
            if stock != ours && known_difference(stream.label, request, stock, &ours).is_none() {
                assert!(served(stock).is_some(), "{name}: {ours}; stock: {stock}");
                assert_eq!(served(stock), served(&ours), "{name}");
                *other_pixels.entry(stream.label).or_default() += 1;
            }
        }
    }
    if stock.is_some() {
        assert_eq!(other_pixels, BTreeMap::from([("gray", 5), ("rgb", 5)]));
    }
}

/// The size, the window and the number of rows, for a request that is served:
/// all but the hash of the samples.
fn served(result: &str) -> Option<&str> {
    let (shape, _hash) = result.rsplit_once(' ')?;
    shape.contains("rows ").then_some(shape)
}

/// Why a request may do something else than on stock libjpeg: what this crate
/// serves beyond it, and what it refuses because it cannot deliver it yet.
/// None of these writes past a row
/// ([`nothing_is_written_outside_the_published_rows`]).
fn known_difference(
    label: &str,
    request: Request,
    stock: &str,
    ours: &str,
) -> Option<&'static str> {
    const NO_CONVERSION: &str = "error 28 at jpeg_start_decompress";
    const NOT_IMPLEMENTED: &str = "error 48 at jpeg_start_decompress";
    let Request {
        mode, color_space, ..
    } = request;
    let other_samples: bool = served(stock).is_some() && served(stock) == served(ours);
    let only_ours: bool = stock.ends_with(NO_CONVERSION) && served(ours).is_some();

    let four_components: bool = matches!(label, "cmyk" | "ycck");
    let coded_as_ycbcr: bool = matches!(
        label,
        "s444" | "s422" | "s420" | "s440" | "s411" | "one" | "progressive"
    );
    let rgb: bool = matches!(color_space, JCS_RGB | JCS_EXT_RGB..=JCS_EXT_ARGB);

    if label == "two" && ours.ends_with(NOT_IMPLEMENTED) {
        return Some("a frame of two components is refused");
    }
    if mode == "quantize" && ours.ends_with(NOT_IMPLEMENTED) {
        return Some("quantize_colors is refused (P4-96)");
    }
    if mode == "raw" && request.denom != 1 && ours.ends_with(NOT_IMPLEMENTED) {
        return Some("raw-data output at another scale is refused (P4-307)");
    }
    if color_space == JCS_YCBCR && (only_ours || (coded_as_ycbcr && other_samples)) {
        return Some("JCS_YCbCr is answered with RGB samples (P4-99)");
    }
    if label == "ycck"
        && (mode == "declared" || color_space == JCS_YCCK)
        && served(stock).is_some()
        && ours.ends_with(NO_CONVERSION)
    {
        return Some("the stored YCCK samples are refused (P4-99)");
    }
    if rgb && (four_components || label == "lossless_gray") {
        // The crop of a lossless frame is refused by both, here one call later.
        let refused_later: bool =
            stock.ends_with(NO_CONVERSION) && ours.ends_with("error 48 at jpeg_crop_scanline");
        if only_ours || refused_later {
            return Some("RGB is served from CMYK, YCCK and lossless grayscale (P4-64)");
        }
    }
    if mode == "skip"
        && label.starts_with("lossless")
        && stock.ends_with("error 48 at jpeg_skip_scanlines")
        && served(ours).is_some()
    {
        return Some("rows of a lossless frame can be skipped");
    }
    // See `a_cropped_row_is_a_part_of_the_whole_row` for what is served.
    if mode == "crop" && matches!(label, "s422" | "s420" | "progressive") && other_samples {
        return Some("chroma at the edges of a crop comes from the whole image (P4-103)");
    }
    None
}

fn stream(label: &str) -> Vec<u8> {
    streams()
        .into_iter()
        .find(|stream: &Stream| stream.label == label)
        .expect("a stream of that name")
        .jpeg
}

fn twelve_bit_file(width: usize, height: usize, sampling: Subsampling) -> Vec<u8> {
    let samples: Vec<i16> = (0..width * height * 3)
        .map(|i: usize| (i % 4096) as i16)
        .collect();
    compress_12bit(&samples, width, height, 3, 90, sampling).expect("a 12-bit file")
}

/// The rows of a started decompressor, read to the end.
fn read_image(dec: &mut Decompressor) -> Vec<u8> {
    let mut rows: Rows = dec.allocate_rows();
    dec.read_all(&mut rows);
    assert_eq!((rows.served, rows.past()), (dec.size().1, 0));
    rows.image()
}

/// A read holds itself to the published row, whatever has changed it: the
/// application itself, or `jpeg_core_output_dimensions`, which has no state
/// that it must be called in.
#[test]
fn a_read_never_writes_another_row_than_the_published_one() {
    let changes: [(&str, fn(&mut Decompressor)); 4] = [
        ("half the width", |dec| {
            dec.cinfo.scale_denom = 2;
            dec.core();
        }),
        ("twice the width", |dec| {
            dec.cinfo.scale_num = 2;
            dec.core();
        }),
        ("one column", |dec| dec.cinfo.output_width = 1),
        ("one component", |dec| dec.cinfo.output_components = 1),
    ];
    let jpeg: Vec<u8> = stream("s420");
    for color_space in [JCS_RGB, JCS_EXT_BGRX, JCS_RGB565] {
        let mut dec: Decompressor = Decompressor::open(&jpeg);
        dec.cinfo.out_color_space = color_space;
        assert!(dec.start());
        let started: (usize, usize, usize) = dec.size();
        for (what, change) in changes {
            change(&mut dec);
            let mut rows: Rows = Rows::new(dec.size().0 * dec.size().2, 1);
            assert_eq!(dec.read(&mut rows, 1), 0, "{what} of {color_space}");
            assert_eq!(raised().map(|error| error.0), Some(JERR_BUFFER_SIZE));
            assert!(rows.untouched());
            (dec.cinfo.scale_num, dec.cinfo.scale_denom) = (1, 1);
            dec.core();
            dec.cinfo.output_components = started.2 as c_int;
            assert_eq!(dec.size(), started);
        }
        read_image(&mut dec);
        dec.finish();
    }
}

/// Between a start that has accepted a request and the decode that comes
/// later, no other size can be calculated, as on stock libjpeg (which is then
/// in state 203 or 207), and none that `jpeg_core_output_dimensions` publishes
/// is overrun. The decode published its own size once more, over the one that
/// the application had sized its rows from.
#[test]
fn no_size_published_before_a_late_decode_is_overrun() {
    let jpeg: Vec<u8> = stream("progressive");
    for (buffered, state) in [(false, DSTATE_PRELOAD), (true, DSTATE_SCANNING)] {
        // What the application changes before the decode: the size, the
        // components, or both. Each needs an image that is not decoded yet.
        for (scale_denom, gray) in [(2, false), (1, true), (2, true)] {
            let mut dec: Decompressor = Decompressor::new();
            dec.suspend_over(&jpeg);
            // SAFETY: a created decompressor over the live source of
            // `suspend_over`.
            let feed = |dec: &mut Decompressor| unsafe { feed(dec.cinfo.src.cast()) };
            // SAFETY: as above.
            while unsafe { jpeg_read_header(dec.ptr(), 1) } != JPEG_HEADER_OK {
                assert!(feed(&mut dec));
            }
            dec.cinfo.buffered_image = c_int::from(buffered);
            assert_eq!(dec.start(), buffered);
            let started: (usize, usize, usize) = dec.size();

            // The documented way to change them is refused now ...
            dec.cinfo.out_color_space = JCS_GRAYSCALE;
            dec.cinfo.scale_denom = scale_denom;
            dec.calc();
            assert_eq!(raised(), Some((JERR_BAD_STATE, state)));
            assert_eq!(dec.size(), started);
            // ... and what still changes them does not change the image.
            dec.core();
            if gray {
                dec.cinfo.output_components = 1;
            }
            let published: (usize, usize, usize) = (
                started.0.div_ceil(scale_denom as usize),
                started.1.div_ceil(scale_denom as usize),
                if gray { 1 } else { started.2 },
            );
            assert_eq!(dec.size(), published);
            let mut rows: Rows = Rows::new(published.0 * published.2, 1);
            if buffered {
                // SAFETY: a started decompressor.
                while unsafe { jpeg_consume_input(dec.ptr()) } != JPEG_REACHED_EOI {
                    feed(&mut dec);
                }
                // SAFETY: as above.
                assert_eq!(unsafe { jpeg_start_output(dec.ptr(), 1) }, 1);
            } else {
                while !dec.start() {
                    assert!(feed(&mut dec));
                }
            }
            assert_eq!(raised(), None);
            assert_eq!(dec.size(), published);
            assert_eq!(dec.read(&mut rows, 1), 0);
            assert_eq!(raised().map(|error| error.0), Some(JERR_BUFFER_SIZE));
            assert!(rows.untouched());
            assert_eq!(dec.size(), published);

            dec.cinfo.scale_denom = 1;
            dec.core();
            dec.cinfo.output_components = started.2 as c_int;
            read_image(&mut dec);
        }
    }
}

/// A crop serves a part of the whole row, wherever it begins. Stock upsamples
/// the chroma at the edges of the window as at the edges of the image, so its
/// first and last column can differ from the same columns of its own whole
/// row; the ones served here do not. The comparison with the oracle cannot
/// tell that from a wrong column.
#[test]
fn a_cropped_row_is_a_part_of_the_whole_row() {
    for label in [
        "gray",
        "s444",
        "s422",
        "s420",
        "s411",
        "progressive",
        "cmyk",
    ] {
        let jpeg: Vec<u8> = stream(label);
        for num in 1..=16 {
            let started = || -> Decompressor {
                let mut dec: Decompressor = Decompressor::open(&jpeg);
                dec.cinfo.scale_num = num;
                dec.cinfo.scale_denom = 8;
                assert!(dec.start());
                dec
            };
            let mut dec: Decompressor = started();
            let (width, _, pixel): (usize, usize, usize) = dec.size();
            let whole: Vec<u8> = read_image(&mut dec);
            for (x, cropped) in [(0, 1), (width - 1, 1), (width / 3, width / 2)] {
                let mut dec: Decompressor = started();
                assert_eq!(dec.crop(Some(x), cropped), (x, cropped));
                assert_eq!(raised(), None);
                assert_eq!(dec.size().0, cropped);
                let part: Vec<u8> = whole
                    .chunks(width * pixel)
                    .flat_map(|row: &[u8]| row[x * pixel..(x + cropped) * pixel].to_vec())
                    .collect();
                assert!(
                    read_image(&mut dec) == part,
                    "{label} at {num}/8: {cropped} columns from {x} of {width}"
                );
            }
        }
    }
}

/// The window of a crop goes with its image: the next one on the same
/// decompressor is served whole.
#[test]
fn a_crop_does_not_outlive_its_image() {
    let jpeg: Vec<u8> = stream("s420");
    let mut dec: Decompressor = Decompressor::open(&jpeg);
    assert!(dec.start());
    let (size, whole): ((usize, usize, usize), Vec<u8>) = (dec.size(), read_image(&mut dec));
    for finish in [true, false] {
        let mut dec: Decompressor = Decompressor::open(&jpeg);
        assert!(dec.start());
        assert_eq!(dec.crop(Some(16), 16), (16, 16));
        assert_eq!(raised(), None);
        if finish {
            read_image(&mut dec);
            dec.finish();
        } else {
            // SAFETY: a started decompressor.
            unsafe { jpeg_abort_decompress(dec.ptr()) };
        }
        dec.read_header(&jpeg);
        assert!(dec.start());
        assert_eq!(dec.size(), size);
        assert!(read_image(&mut dec) == whole);
    }
}

/// A refused start leaves nothing to read, and the application free to ask
/// for something else.
#[test]
fn nothing_can_be_read_after_a_refused_start() {
    let jpeg: Vec<u8> = stream("s420");
    let mut dec: Decompressor = Decompressor::open(&jpeg);
    dec.cinfo.out_color_space = JCS_YCCK;
    dec.calc();
    let (width, height, components): (usize, usize, usize) = dec.size();
    let mut rows: Rows = Rows::new(width * components, height);
    assert!(!dec.start());
    assert_eq!(raised().map(|error| error.0), Some(JERR_CONVERSION_NOTIMPL));
    assert_eq!(dec.read(&mut rows, 1), 0);
    assert_eq!(raised(), Some((JERR_BAD_STATE, DSTATE_READY)));
    assert!(rows.untouched());
    dec.cinfo.out_color_space = JCS_GRAYSCALE;
    dec.calc();
    assert!(dec.start());
    assert_eq!(dec.size(), (width, height, 1));
    read_image(&mut dec);
}

/// The start settles the request, also when the decode has to wait for the
/// rest of the file: what the application changes afterwards does not count.
#[test]
fn a_request_is_settled_by_the_start() {
    let jpeg: Vec<u8> = stream("s420");
    let mut dec: Decompressor = Decompressor::open(&jpeg);
    dec.cinfo.scale_denom = 2;
    assert!(dec.start());
    let (size, half): ((usize, usize, usize), Vec<u8>) = (dec.size(), read_image(&mut dec));

    let mut dec: Decompressor = Decompressor::new();
    dec.suspend_over(&jpeg);
    // SAFETY: a created decompressor over the live source of `suspend_over`.
    unsafe {
        while jpeg_read_header(dec.ptr(), 1) != JPEG_HEADER_OK {
            assert!(feed(dec.cinfo.src.cast()));
        }
        dec.cinfo.scale_denom = 2;
        dec.cinfo.buffered_image = 1;
        assert!(dec.start());
        assert_eq!(dec.size(), size);
        dec.cinfo.scale_denom = 1;
        dec.cinfo.out_color_space = JCS_EXT_BGRX;
        while jpeg_consume_input(dec.ptr()) != JPEG_REACHED_EOI {
            feed(dec.cinfo.src.cast());
        }
        assert_eq!(jpeg_start_output(dec.ptr(), 1), 1);
    }
    assert_eq!(raised(), None);
    assert!(read_image(&mut dec) == half);
}

/// The decoded image is compared with the request before a row of it can be
/// served. An application that declares a 12-bit frame to be an 8-bit one
/// shows it, because the decoder does not scale such a frame.
#[test]
fn an_image_of_another_size_than_the_request_is_refused() {
    let jpeg: Vec<u8> = twelve_bit_file(24, 17, Subsampling::S420);
    let mut dec: Decompressor = Decompressor::open(&jpeg);
    dec.cinfo.data_precision = 8;
    dec.cinfo.scale_denom = 2;
    dec.calc();
    assert_eq!(dec.size(), (12, 9, 3));
    assert!(!dec.start());
    assert_eq!(raised().map(|error| error.0), Some(JERR_BUFFER_SIZE));
}

/// The raw-data reads write the planes of the unscaled image. They need a
/// start that accepted raw-data output, and none accepts it at another scale.
#[test]
fn raw_data_is_read_only_after_a_raw_data_start() {
    for jpeg in [stream("s420"), twelve_bit_file(24, 17, Subsampling::S420)] {
        let mut dec: Decompressor = Decompressor::open(&jpeg);
        let mut planes: [Rows; 3] = dec.allocate_planes();

        dec.cinfo.raw_data_out = 1;
        dec.cinfo.scale_denom = 2;
        assert!(!dec.start());
        assert_eq!(raised().map(|error| error.0), Some(JERR_NOTIMPL));
        assert_eq!(dec.read_raw(&mut planes), 0);
        assert_eq!(raised(), Some((JERR_BAD_STATE, DSTATE_READY)));

        dec.cinfo.raw_data_out = 0;
        dec.cinfo.scale_denom = 1;
        assert!(dec.start());
        assert_eq!(dec.read_raw(&mut planes), 0);
        assert_eq!(raised(), Some((JERR_BAD_STATE, DSTATE_SCANNING)));
        assert!(planes.iter().all(Rows::untouched));

        // SAFETY: a started decompressor.
        unsafe { jpeg_abort_decompress(dec.ptr()) };
        dec.read_header(&jpeg);
        dec.cinfo.raw_data_out = 1;
        assert!(dec.start());
        assert_eq!(dec.read_raw(&mut planes), 16);
        assert_eq!(raised(), None);
        for plane in &planes {
            assert!(!plane.untouched());
            assert_eq!(plane.past(), 0);
        }
    }
}

/// A lossless file of `bits` bits with the tables of a DCT file behind its SOI
/// marker, so that a decoder can take its scan for DCT data.
fn lossless_file_with_dct_tables(bits: usize) -> Vec<u8> {
    let lossless: Vec<u8> = if bits == 8 {
        stream("lossless_rgb")
    } else {
        let image: Vec<u16> = samples(23, 11, 3).into_iter().map(u16::from).collect();
        compress_lossless_arbitrary(&image, 23, 11, 3, 12, 1, 0).expect("a 12-bit lossless file")
    };
    let tables: Vec<u8> = stream("tables");
    let jpeg: Vec<u8> = [&lossless[..2], &tables[2..tables.len() - 2], &lossless[2..]].concat();
    if bits == 8 {
        // Without this the raw read could stop at an error in the scan, and
        // the test would prove nothing.
        let mut dct: Vec<u8> = jpeg.clone();
        for (marker, frame_type) in [([0xFF, 0xC3], Some(0xC0)), ([0xFF, 0xDA], None)] {
            let at: usize = dct
                .windows(2)
                .position(|pair: &[u8]| pair == marker)
                .expect("a frame and a scan header");
            match frame_type {
                Some(code) => dct[at + 1] = code,
                None => {
                    let parameters: usize = at + 5 + 2 * usize::from(dct[at + 4]);
                    dct[parameters..parameters + 3].copy_from_slice(&[0, 63, 0]);
                }
            }
        }
        decompress_raw(&dct).expect("the scan is DCT data as well");
    }
    jpeg
}

/// A decompressor whose start has settled `request` with most of the file
/// still to come, and the application's `change` after that: the start waits
/// for input, or it has returned in buffered-image mode, where the image is
/// decoded later. All the input has arrived when this returns.
fn change_after_the_start(
    jpeg: &[u8],
    buffered: bool,
    request: impl Fn(&mut JpegDecompressPublic),
    change: impl Fn(&mut JpegDecompressPublic),
) -> Decompressor {
    let mut dec: Decompressor = Decompressor::new();
    dec.suspend_over(jpeg);
    // SAFETY: a created decompressor over the live source of `suspend_over`.
    unsafe {
        while jpeg_read_header(dec.ptr(), 1) != JPEG_HEADER_OK {
            assert!(feed(dec.cinfo.src.cast()));
        }
        dec.cinfo.buffered_image = c_int::from(buffered);
        request(&mut dec.cinfo);
        assert_eq!(dec.start(), buffered);
        change(&mut dec.cinfo);
        if buffered {
            while jpeg_consume_input(dec.ptr()) != JPEG_REACHED_EOI {
                feed(dec.cinfo.src.cast());
            }
            assert_eq!(jpeg_start_output(dec.ptr(), 1), 1);
        } else {
            while !dec.start() {
                assert!(feed(dec.cinfo.src.cast()));
            }
        }
    }
    assert_eq!(raised(), None);
    dec
}

/// The first raw read of `dec`: the lines served, the error, and whether the
/// planes are untouched.
fn first_raw_read(dec: &mut Decompressor) -> (u32, Option<c_int>, bool) {
    let mut planes: [Rows; 3] = dec.allocate_planes();
    let lines: u32 = dec.read_raw(&mut planes);
    (
        lines,
        raised().map(|error| error.0),
        planes.iter().all(Rows::untouched),
    )
}

/// A lossless frame has no DCT blocks, and stock refuses the raw reads of it
/// before anything else but the precision (`jdapistd.c:695-699`). Its start
/// switches `raw_data_out` off, but an application can switch it on again
/// before the image is decoded. The 8-bit read then took the scan for DCT
/// data, if the file brought the tables, and wrote rows of whole blocks into
/// planes of single samples.
#[test]
fn a_lossless_frame_has_no_raw_data() {
    for bits in [8, 12] {
        let jpeg: Vec<u8> = lossless_file_with_dct_tables(bits);
        for buffered in [false, true] {
            let mut dec: Decompressor =
                change_after_the_start(&jpeg, buffered, |_| (), |cinfo| cinfo.raw_data_out = 1);
            assert_eq!(
                first_raw_read(&mut dec),
                (0, Some(JERR_NOTIMPL), true),
                "{bits} bits, buffered image: {buffered}"
            );
        }
        // Set before the start, it changes nothing: there are rows to read.
        let mut dec: Decompressor = Decompressor::open(&jpeg);
        dec.cinfo.raw_data_out = 1;
        assert!(dec.start());
        assert_eq!(first_raw_read(&mut dec), (0, Some(JERR_NOTIMPL), true));
        if bits == 8 {
            let mut row: Rows = Rows::new(dec.size().0 * 3, 1);
            assert_eq!((dec.read(&mut row, 1), raised()), (1, None));
        }
    }
}

/// The planes are those of the unscaled image (P4-307), so they do not answer
/// a start that accepted another scale, whenever `raw_data_out` was set.
#[test]
fn a_scaled_start_has_no_raw_data() {
    let jpeg: Vec<u8> = stream("s420");
    for buffered in [false, true] {
        for (scale_denom, answer) in [(1, (16, None, false)), (2, (0, Some(JERR_NOTIMPL), true))] {
            let mut dec: Decompressor = change_after_the_start(
                &jpeg,
                buffered,
                |cinfo| cinfo.scale_denom = scale_denom,
                |cinfo| cinfo.raw_data_out = 1,
            );
            assert_eq!(
                first_raw_read(&mut dec),
                answer,
                "1/{scale_denom}, buffered image: {buffered}"
            );
        }
    }
}

/// A start that accepts raw data converts no colours, so it publishes no row:
/// with `JCS_RGB565` the reads wrote the decoder's three bytes a pixel into
/// rows of two. Stock's state says that the output is raw data
/// (`jdapistd.c:170`), and the shim's says so outside buffered-image mode
/// (P4-13). An application that switches `raw_data_out` off again changes the
/// state of both, though stock has built no output pipeline. The shim refuses
/// the rows with the error of the other cases.
#[test]
fn a_raw_data_start_has_no_rows() {
    for jpeg in [stream("s420"), twelve_bit_file(24, 17, Subsampling::S420)] {
        for buffered in [false, true] {
            for raw_data_out in [0, 1] {
                let mut dec: Decompressor = change_after_the_start(
                    &jpeg,
                    buffered,
                    |cinfo| {
                        cinfo.raw_data_out = 1;
                        cinfo.out_color_space = JCS_RGB565;
                    },
                    |cinfo| cinfo.raw_data_out = raw_data_out,
                );
                let twelve_bits: bool = dec.cinfo.data_precision == 12;
                let pixel: usize = if twelve_bits { 4 } else { 2 };
                let mut row: Rows = Rows::new(dec.size().0 * pixel, 1);
                let lines: usize = if twelve_bits {
                    dec.read_twelve_bit_row(&mut row) as usize
                } else {
                    dec.read(&mut row, 1)
                };
                assert_eq!(
                    (lines, raised(), row.untouched()),
                    (0, Some((JERR_BAD_STATE, DSTATE_RAW_OK)), true),
                    "buffered image: {buffered}, raw_data_out: {raw_data_out}"
                );
            }
        }
    }
}

/// 12-bit rows are served unscaled. So a fraction that libjpeg rounds to the
/// full size is served, now that it is calculated as libjpeg does, and any
/// other is refused.
#[test]
fn a_twelve_bit_image_is_served_at_every_fraction_that_means_full_size() {
    let (width, height): (usize, usize) = (24, 17);
    let jpeg: Vec<u8> = twelve_bit_file(width, height, Subsampling::S420);
    let mut first: Option<Vec<u8>> = None;
    for (num, denom) in [(1, 1), (8, 8), (15, 16)] {
        let mut dec: Decompressor = Decompressor::open(&jpeg);
        dec.cinfo.scale_num = num;
        dec.cinfo.scale_denom = denom;
        dec.calc();
        assert_eq!(dec.size(), (width, height, 3), "{num}/{denom}");
        assert!(dec.start(), "{num}/{denom}");
        // The 8-bit read is not the one for this image.
        let mut row: Rows = Rows::new(width * 3 * 2, 1);
        assert_eq!(dec.read(&mut row, 1), 0);
        assert_eq!(raised(), Some((JERR_BAD_PRECISION, 12)));
        assert!(row.untouched());
        assert_eq!(dec.read_twelve_bit_row(&mut row), 1);
        assert_eq!(raised(), None);
        assert_eq!(row.past(), 0);
        let row: Vec<u8> = row.bytes()[..width * 3 * 2].to_vec();
        assert!(*first.get_or_insert_with(|| row.clone()) == row);
    }
    for (num, denom) in [(7, 8), (9, 8), (1, 2), (2, 1)] {
        let mut dec: Decompressor = Decompressor::open(&jpeg);
        dec.cinfo.scale_num = num;
        dec.cinfo.scale_denom = denom;
        assert!(!dec.start(), "{num}/{denom}");
        assert_eq!(raised().map(|error| error.0), Some(JERR_NOTIMPL));
    }
}

/// An image of one pixel is that pixel at every fraction up to the full size.
/// The first version of P4-353 refused it with the larger ones.
#[test]
fn a_twelve_bit_pixel_is_served_at_every_smaller_fraction() {
    let jpeg: Vec<u8> = twelve_bit_file(1, 1, Subsampling::S420);
    let mut first: Option<Vec<u8>> = None;
    for (num, denom) in [(1, 1), (7, 8), (5, 8), (1, 2), (1, 8), (1, 1000)] {
        let mut dec: Decompressor = Decompressor::open(&jpeg);
        dec.cinfo.scale_num = num;
        dec.cinfo.scale_denom = denom;
        assert!(dec.start(), "{num}/{denom}: {:?}", raised());
        assert_eq!(dec.size(), (1, 1, 3), "{num}/{denom}");
        let mut row: Rows = Rows::new(3 * 2, 1);
        assert_eq!(dec.read_twelve_bit_row(&mut row), 1);
        assert_eq!((raised(), row.past()), (None, 0));
        let row: Vec<u8> = row.bytes()[..3 * 2].to_vec();
        assert_eq!(*first.get_or_insert_with(|| row.clone()), row);
    }
    // Two pixels to a side, and an image that keeps its size but not its
    // samples.
    let seven: Vec<u8> = twelve_bit_file(7, 7, Subsampling::S420);
    for (jpeg, num) in [(&jpeg, 9), (&seven, 7)] {
        let mut dec: Decompressor = Decompressor::open(jpeg);
        dec.cinfo.scale_num = num;
        dec.cinfo.scale_denom = 8;
        assert!(!dec.start(), "{num}/8");
        assert_eq!(raised().map(|error| error.0), Some(JERR_NOTIMPL));
    }
}

/// The planes are the ones the header described, or none: `jpeg_mem_src` can
/// install another file at any time. Stock decodes its bytes as if they were
/// the rest of the first one, so it stays inside the planes of that one.
#[test]
fn a_raw_read_keeps_to_the_blocks_of_the_header() {
    let eight_bits = |width: usize, height: usize, factors: &[(u8, u8)]| -> Vec<u8> {
        Encoder::new(&samples(width, height, 3), width, height, PixelFormat::Rgb)
            .sampling_factors(factors.to_vec())
            .encode()
            .expect("an 8-bit file")
    };
    const S420: &[(u8, u8)] = &[(2, 2), (1, 1), (1, 1)];
    let first: [Vec<u8>; 2] = [
        eight_bits(24, 17, S420),
        twelve_bit_file(24, 17, Subsampling::S420),
    ];
    let others: [[Vec<u8>; 4]; 2] = [
        [
            eight_bits(40, 17, S420),
            eight_bits(24, 40, S420),
            eight_bits(24, 17, &[(1, 1), (1, 1), (1, 1)]),
            Encoder::new(&samples(24, 17, 1), 24, 17, PixelFormat::Grayscale)
                .encode()
                .expect("a grayscale file"),
        ],
        [
            twelve_bit_file(40, 17, Subsampling::S420),
            twelve_bit_file(24, 40, Subsampling::S420),
            twelve_bit_file(24, 17, Subsampling::S444),
            compress_12bit(&[7; 24 * 17], 24, 17, 1, 90, Subsampling::S444)
                .expect("a grayscale file"),
        ],
    ];
    for (first, others) in first.iter().zip(&others) {
        for other in others.iter().chain([first]) {
            let mut dec: Decompressor = Decompressor::open(first);
            dec.cinfo.raw_data_out = 1;
            assert!(dec.start());
            let mut planes: [Rows; 3] = dec.allocate_planes();
            dec.read_from(other);
            let lines: u32 = dec.read_raw(&mut planes);
            let error: Option<c_int> = raised().map(|error| error.0);
            if std::ptr::eq(other, first) {
                assert_eq!((lines, error), (16, None));
                assert!(planes.iter().all(|plane: &Rows| plane.past() == 0));
            } else {
                assert_eq!((lines, error), (0, Some(JERR_BUFFER_SIZE)));
                assert!(planes.iter().all(Rows::untouched));
            }
        }
    }
}

/// The arrays of `jpeg_read_coefficients` have no size of their own: the
/// application reads and writes the blocks that `comp_info` names. Stock
/// refuses every other file here, because it meets a second SOI marker.
#[test]
fn the_coefficient_arrays_hold_the_blocks_of_the_header() {
    const S420: &[(u8, u8)] = &[(2, 2), (1, 1), (1, 1)];
    const S444: &[(u8, u8)] = &[(1, 1), (1, 1), (1, 1)];
    let file = |width: usize, height: usize, factors: &[(u8, u8)]| -> Vec<u8> {
        Encoder::new(&samples(width, height, 3), width, height, PixelFormat::Rgb)
            .sampling_factors(factors.to_vec())
            .encode()
            .expect("a colour file")
    };
    let gray: Vec<u8> = Encoder::new(&samples(40, 40, 1), 40, 40, PixelFormat::Grayscale)
        .encode()
        .expect("a grayscale file");
    let first: Vec<u8> = file(40, 40, S444);
    let smaller: [Vec<u8>; 4] = [
        file(24, 40, S444),
        file(40, 24, S444),
        file(40, 40, S420),
        gray,
    ];
    let served = |other: &[u8]| -> (bool, Option<c_int>) {
        let mut dec: Decompressor = Decompressor::open(&first);
        dec.read_from(other);
        // SAFETY: a decompressor whose header has been read, and a live source.
        let arrays: *mut c_void = unsafe { jpeg_read_coefficients(dec.ptr()) };
        (!arrays.is_null(), raised().map(|error| error.0))
    };
    for other in &smaller {
        assert_eq!(served(other), (false, Some(JERR_SOI_DUPLICATE)));
    }
    assert_eq!(served(&first), (true, None));
}

/// The file without its DHT segments, and without each one of them.
fn without_huffman_tables(jpeg: &[u8]) -> Vec<Vec<u8>> {
    let without = |missing: Option<usize>| -> (usize, Vec<u8>) {
        let (mut kept, mut at, mut tables): (Vec<u8>, usize, usize) = (vec![0xFF, 0xD8], 2, 0);
        while jpeg[at + 1] != 0xDA {
            let end: usize = at + 2 + usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
            let is_table: bool = jpeg[at + 1] == 0xC4;
            if !is_table || missing.is_some_and(|missing: usize| missing != tables) {
                kept.extend_from_slice(&jpeg[at..end]);
            }
            tables += usize::from(is_table);
            at = end;
        }
        kept.extend_from_slice(&jpeg[at..]);
        (tables, kept)
    };
    let (tables, none) = without(None);
    assert!(tables >= 2, "one DHT segment to a table");
    std::iter::once(none)
        .chain((0..tables).map(|table: usize| without(Some(table)).1))
        .collect()
}

/// P4-360: `jinit_huff_decoder` gives every empty slot the standard table, so
/// a sequential file may leave its Huffman tables out, as Motion-JPEG frames
/// do. The start asks the decoder for the file's markers, and that lost the
/// tables: the first version of P4-353 refused such a file, which every
/// release had served.
#[test]
fn a_file_without_huffman_tables_is_served_like_the_whole_one() {
    let request = |mode: &'static str, num: u32, denom: u32| Request {
        mode,
        color_space: -1,
        num,
        denom,
    };
    let requests: [Request; 7] = [
        request("rows", 1, 1),
        request("rows", 1, 2),
        request("all", 1, 1),
        request("skip", 1, 1),
        request("buffered", 1, 1),
        request("slow", 1, 1),
        request("slowbuf", 1, 1),
    ];
    let mut files: Vec<Stream> = Vec::new();
    let mut expected: Vec<String> = Vec::new();
    for label in ["gray", "s444", "s422", "s420", "rgb", "cmyk"] {
        let whole: Vec<u8> = stream(label);
        for jpeg in without_huffman_tables(&whole) {
            files.push(Stream { label, jpeg });
            expected.extend(requests.map(|request: Request| {
                let (whole, _): (String, Vec<String>) = decompress(&whole, request);
                assert!(served(&whole).is_some(), "{label} {}", request.text());
                whole
            }));
        }
    }
    let ours: Vec<String> = files
        .iter()
        .flat_map(|file: &Stream| {
            requests.map(|request: Request| decompress(&file.jpeg, request).0)
        })
        .collect();
    assert_eq!(ours, expected);
    for file in &files {
        let mut dec: Decompressor = Decompressor::open(&file.jpeg);
        // SAFETY: a decompressor whose header has been read, and a live source.
        let arrays: *mut c_void = unsafe { jpeg_read_coefficients(dec.ptr()) };
        assert!(!arrays.is_null(), "{}: no coefficients", file.label);
        assert_eq!(raised(), None, "{}: no coefficients", file.label);
        // The helper below has planes for three components.
        if file.label.starts_with('s') {
            let mut dec: Decompressor = Decompressor::open(&file.jpeg);
            dec.cinfo.raw_data_out = 1;
            assert!(dec.start(), "{}: {:?}", file.label, raised());
            let (lines, error, _) = first_raw_read(&mut dec);
            assert!(lines > 0 && error.is_none(), "{}: {error:?}", file.label);
        }
    }

    // Stock's answers, file by file: its oracle names a file by the label.
    for (file, expected) in files.iter().zip(expected.chunks(requests.len())) {
        if let Some(stock) = stock_answers(std::slice::from_ref(file), &requests) {
            assert_eq!(stock, expected, "{}", file.label);
        }
    }
}

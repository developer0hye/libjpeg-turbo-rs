//! Issue #742 (P4-164 gap 1): the stdio source window
//! (`next_input_byte` / `bytes_in_buffer`) must point at live memory after a
//! decode ends, and after `jpeg_finish_decompress` it must hold what stock's
//! does.
//!
//! The shim's stdio drain publishes the window over the `Owned` buffer it
//! fills in `jpeg_read_header`. `jpeg_finish_decompress`,
//! `jpeg_abort_decompress`, and the tables-only and table-splice paths of
//! `jpeg_read_header` used to drop that buffer and leave the window over freed
//! memory: after finish, a two-image file advertised `bytes_in_buffer = 5770`
//! (the first image, freed) where stock advertises 2422, the start of the
//! second image. The canonical multi-image consumer idiom,
//! `bytes_in_buffer == 0 ? fill_input_buffer() : read the window`, then read
//! freed memory instead of refilling. ASan reports it as a
//! `heap-use-after-free` READ on current `main` before this fix.
//!
//! Stock (`jdatasrc.c`) keeps one permanent `INPUT_BUF_SIZE` buffer, so after
//! finish its window is the unconsumed tail of the chunk that held the EOI,
//! and the next `jpeg_read_header` parses from it. The C oracle
//! (`examples/classic_source_window_oracle.c`) prints that window, and the
//! bytes the consumer idiom returns, for one image, two images, a short and a
//! long trailer, `jpeg_abort_decompress` and `jpeg_abort` after finish, a
//! tables-only datastream followed by an abbreviated image, and a fill served
//! before `jpeg_read_header` (P4-164 gap 2, which the same fix closes: the
//! drain now starts from the published window). The shim runs the same
//! sequence in process and must print the same thing.
//!
//! `consumer_idiom_reads_only_live_source_bytes` needs no oracle and is the
//! test the sanitizer job runs: it drives the idiom after every drop site,
//! including the mid-image aborts the oracle cannot compare (gap 4), and
//! checks the bytes against the file itself.

use std::cell::Cell;
use std::ffi::{c_int, c_void, CString};
use std::path::PathBuf;

mod helpers;

use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg_CreateDecompress, jpeg_abort, jpeg_abort_decompress, jpeg_destroy_decompress,
    jpeg_finish_decompress, jpeg_read_header, jpeg_read_scanlines, jpeg_start_decompress,
    jpeg_std_error, jpeg_stdio_src, JpegDecompressPublic, JpegErrorMgr,
};

/// Baseline 227x149 4:2:0, 5770 bytes: its EOI ends inside the second
/// 4096-byte chunk, so stock's post-finish window is a strict chunk tail.
static FIRST: &[u8] = include_bytes!("../../../references/libjpeg-turbo/testimages/testorig.jpg");
/// Progressive 227x149, 5756 bytes: the second image of the two-image file.
static SECOND: &[u8] =
    include_bytes!("../../../references/libjpeg-turbo/testimages/testimgint.jpg");

/// `jpeglib.h`: `JPEG_HEADER_OK`, `JPEG_HEADER_TABLES_ONLY`.
const JPEG_HEADER_OK: c_int = 1;
const JPEG_HEADER_TABLES_ONLY: c_int = 2;
/// FNV-1a offset basis, as the oracle's `FNV_BASIS`.
const FNV_BASIS: u32 = 2_166_136_261;

thread_local! {
    static FIRED: Cell<bool> = const { Cell::new(false) };
    static MSG_CODE: Cell<c_int> = const { Cell::new(0) };
    static WARNED: Cell<bool> = const { Cell::new(false) };
}

unsafe extern "C" fn recording_error_exit(cinfo: *mut c_void) {
    // SAFETY: the error path reads only the leading `err` pointer.
    unsafe {
        let err_ptr: *mut JpegErrorMgr = (cinfo as *const *mut JpegErrorMgr).read();
        if !FIRED.with(|f| f.get()) {
            FIRED.with(|f| f.set(true));
            MSG_CODE.with(|c| c.set(std::ptr::addr_of!((*err_ptr).msg_code).read()));
        }
    }
}

unsafe extern "C" fn recording_emit_message(_cinfo: *mut c_void, msg_level: c_int) {
    if msg_level < 0 {
        WARNED.with(|w| w.set(true));
    }
}

unsafe extern "C" fn quiet_output_message(_cinfo: *mut c_void) {}

fn fired() -> bool {
    FIRED.with(|f| f.get())
}

fn fnv1a(bytes: &[u8], mut hash: u32) -> u32 {
    for &b in bytes {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(16_777_619);
    }
    hash
}

/// The fixture files, written once per test into a private temp directory.
struct Fixtures {
    dir: PathBuf,
    single: CString,
    double: CString,
    trailer64: CString,
    trailer8k: CString,
    tables: CString,
    /// The abbreviated image that follows the tables-only datastream
    /// (SOI, every DQT/DHT, EOI) in `tables`.
    abbreviated: Vec<u8>,
    trailer64_bytes: Vec<u8>,
    trailer8k_bytes: Vec<u8>,
}

impl Fixtures {
    fn new(tag: &str) -> Self {
        let dir: PathBuf =
            std::env::temp_dir().join(format!("p4164_window_{tag}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create fixture dir");

        let (tables_only, abbreviated): (Vec<u8>, Vec<u8>) = split_tables(FIRST);
        let trailer64_bytes: Vec<u8> = (0..64u8).map(|i| 0xA0u8.wrapping_add(i)).collect();
        let trailer8k_bytes: Vec<u8> = (0..8192u32).map(|i| (i & 0x7F) as u8).collect();

        let write = |name: &str, parts: &[&[u8]]| -> CString {
            let path: PathBuf = dir.join(name);
            std::fs::write(&path, parts.concat()).expect("write fixture");
            CString::new(path.to_str().expect("utf8 path")).expect("no NUL")
        };
        let single: CString = write("single.jpg", &[FIRST]);
        let double: CString = write("double.jpg", &[FIRST, SECOND]);
        let trailer64: CString = write("trailer64.bin", &[FIRST, &trailer64_bytes]);
        let trailer8k: CString = write("trailer8k.bin", &[FIRST, &trailer8k_bytes]);
        let tables: CString = write("tables.bin", &[&tables_only, &abbreviated]);
        Fixtures {
            dir,
            single,
            double,
            trailer64,
            trailer8k,
            tables,
            abbreviated,
            trailer64_bytes,
            trailer8k_bytes,
        }
    }

    fn args(&self) -> Vec<&str> {
        [
            &self.single,
            &self.double,
            &self.trailer64,
            &self.trailer8k,
            &self.tables,
        ]
        .iter()
        .map(|c| c.to_str().expect("utf8 path"))
        .collect()
    }
}

impl Drop for Fixtures {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Split a JPEG into a tables-only datastream (SOI, its DQT and DHT
/// segments, EOI) and the abbreviated image that remains (SOI, every other
/// segment, the scan, EOI) — libjpeg.txt's "abbreviated datastream" pair.
fn split_tables(jpeg: &[u8]) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(&jpeg[..2], &[0xFF, 0xD8], "fixture starts with SOI");
    let mut tables: Vec<u8> = vec![0xFF, 0xD8];
    let mut image: Vec<u8> = vec![0xFF, 0xD8];
    let mut i: usize = 2;
    loop {
        assert_eq!(jpeg[i], 0xFF, "marker at {i}");
        let marker: u8 = jpeg[i + 1];
        if marker == 0xDA {
            image.extend_from_slice(&jpeg[i..]);
            break;
        }
        let len: usize = (usize::from(jpeg[i + 2]) << 8) | usize::from(jpeg[i + 3]);
        let segment: &[u8] = &jpeg[i..i + 2 + len];
        if marker == 0xDB || marker == 0xC4 {
            tables.extend_from_slice(segment);
        } else {
            image.extend_from_slice(segment);
        }
        i += 2 + len;
    }
    tables.extend_from_slice(&[0xFF, 0xD9]);
    (tables, image)
}

extern "C" {
    fn fopen(path: *const std::ffi::c_char, mode: *const std::ffi::c_char) -> *mut c_void;
    fn fclose(f: *mut c_void) -> c_int;
}

/// One decompress object over one open file, with the oracle's handlers.
struct Case {
    cinfo: Box<JpegDecompressPublic>,
    _err: Box<JpegErrorMgr>,
    file: *mut c_void,
}

impl Case {
    fn open(path: &CString) -> Self {
        FIRED.with(|f| f.set(false));
        MSG_CODE.with(|c| c.set(0));
        WARNED.with(|w| w.set(false));
        let mut err: Box<JpegErrorMgr> = Box::new(unsafe { std::mem::zeroed() });
        let mut cinfo: Box<JpegDecompressPublic> = Box::new(unsafe { std::mem::zeroed() });
        let mode: CString = CString::new("rb").expect("mode");
        // SAFETY: zeroed mirror + std_error + recording handlers, then the
        // stdio source over a file this case owns until `Drop`.
        let file: *mut c_void = unsafe {
            let errp: *mut JpegErrorMgr = jpeg_std_error(&mut *err);
            (*errp).error_exit = Some(recording_error_exit);
            (*errp).emit_message = Some(recording_emit_message);
            (*errp).output_message = Some(quiet_output_message);
            cinfo.err = errp;
            let p: *mut c_void = &mut *cinfo as *mut JpegDecompressPublic as *mut c_void;
            jpeg_CreateDecompress(p, 80, std::mem::size_of::<JpegDecompressPublic>());
            let f: *mut c_void = fopen(path.as_ptr(), mode.as_ptr());
            assert!(!f.is_null(), "fopen({path:?})");
            jpeg_stdio_src(p, f);
            f
        };
        Case {
            cinfo,
            _err: err,
            file,
        }
    }

    fn ptr(&mut self) -> *mut c_void {
        &mut *self.cinfo as *mut JpegDecompressPublic as *mut c_void
    }

    /// The published window, copied out — a read of exactly the bytes a C
    /// consumer would read, so a dangling window is a sanitizer report.
    fn window(&self) -> Vec<u8> {
        // SAFETY: `src` is the shim's stdio manager; the window is the
        // memory under test.
        unsafe {
            let src = &*self.cinfo.src;
            if src.bytes_in_buffer == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(src.next_input_byte, src.bytes_in_buffer).to_vec()
            }
        }
    }

    fn header(&mut self, require_image: bool) -> c_int {
        let p: *mut c_void = self.ptr();
        // SAFETY: the classic sequence on a live object.
        unsafe { jpeg_read_header(p, c_int::from(require_image)) }
    }

    /// Start, read every scanline, optionally finish; returns the rows read.
    fn decode(&mut self, finish: bool) -> u32 {
        let p: *mut c_void = self.ptr();
        // SAFETY: the classic sequence on a live object, one row at a time
        // into a row buffer sized from the published output geometry.
        unsafe {
            let _ = jpeg_start_decompress(p);
            if fired() {
                return 0;
            }
            let stride: usize = self.cinfo.output_width as usize
                * usize::try_from(self.cinfo.output_components).expect("components");
            let mut row: Vec<u8> = vec![0; stride];
            while !fired() && self.cinfo.output_scanline < self.cinfo.output_height {
                let mut rows: [*mut u8; 1] = [row.as_mut_ptr()];
                if jpeg_read_scanlines(p, rows.as_mut_ptr(), 1) == 0 {
                    break;
                }
            }
            let rows_read: u32 = self.cinfo.output_scanline;
            if finish && !fired() {
                let _ = jpeg_finish_decompress(p);
            }
            rows_read
        }
    }

    /// The consumer idiom `bytes_in_buffer == 0 ? fill : take the window`,
    /// until the first dry fill (the one that warns `JWRN_JPEG_EOF`).
    fn rest(&mut self) -> Vec<u8> {
        let p: *mut c_void = self.ptr();
        WARNED.with(|w| w.set(false));
        let mut out: Vec<u8> = Vec::new();
        // SAFETY: the idiom drives the shim's own manager through the ABI.
        unsafe {
            for _ in 0..64 {
                if (*self.cinfo.src).bytes_in_buffer == 0 {
                    let fill = (*self.cinfo.src).fill_input_buffer.expect("fill installed");
                    let _ = fill(p);
                    assert!(
                        !fired(),
                        "fill raised error_exit (code {}), not the EOF warning",
                        MSG_CODE.with(|c| c.get())
                    );
                    if WARNED.with(|w| w.get()) {
                        break;
                    }
                }
                out.extend_from_slice(&self.window());
                let src = &mut *self.cinfo.src;
                src.next_input_byte = src.next_input_byte.add(src.bytes_in_buffer);
                src.bytes_in_buffer = 0;
            }
        }
        out
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        let p: *mut c_void = self.ptr();
        // SAFETY: created in `open`; the file outlives the object's use.
        unsafe {
            jpeg_destroy_decompress(p);
            fclose(self.file);
        }
    }
}

/// The oracle's trace lines for one case. Mirrors `CASE_BEGIN`/`CASE_END`:
/// the first error ends the case with `<tag> err <code>`.
struct Trace<'a> {
    out: &'a mut String,
    tag: &'static str,
}

impl Trace<'_> {
    /// `false` (and the err line) once the error handler has fired.
    fn ok(&mut self) -> bool {
        if fired() {
            let code: c_int = MSG_CODE.with(|c| c.get());
            self.out.push_str(&format!("{} err {code}\n", self.tag));
            return false;
        }
        true
    }

    fn window(&mut self, stage: &str, case: &Case) {
        let w: Vec<u8> = case.window();
        self.out.push_str(&format!(
            "{} {stage} bib {} hash {:08x}\n",
            self.tag,
            w.len(),
            fnv1a(&w, FNV_BASIS)
        ));
    }

    fn rest(&mut self, case: &mut Case) {
        let r: Vec<u8> = case.rest();
        self.out.push_str(&format!(
            "{} rest len {} hash {:08x}\n",
            self.tag,
            r.len(),
            fnv1a(&r, FNV_BASIS)
        ));
    }

    fn line(&mut self, text: String) {
        self.out.push_str(&format!("{} {text}\n", self.tag));
    }
}

/// Runs `body` as one oracle case; a fired error ends it.
fn run_case(
    out: &mut String,
    tag: &'static str,
    path: &CString,
    body: impl FnOnce(&mut Trace, &mut Case) -> Option<()>,
) {
    let mut case: Case = Case::open(path);
    let mut trace: Trace = Trace { out, tag };
    if trace.ok() {
        let _ = body(&mut trace, &mut case);
    }
}

/// Bail out of a case body once the error handler fired.
macro_rules! check {
    ($t:expr) => {
        if !$t.ok() {
            return None;
        }
    };
}

fn our_trace(fx: &Fixtures) -> String {
    let mut out: String = String::new();

    run_case(&mut out, "s1", &fx.single, |t, c| {
        c.header(true);
        let rows: u32 = c.decode(true);
        check!(t);
        t.line(format!("rows {rows}"));
        t.window("finish", c);
        t.rest(c);
        Some(())
    });

    run_case(&mut out, "d1", &fx.double, |t, c| {
        c.header(true);
        let rows: u32 = c.decode(true);
        check!(t);
        t.line(format!("rows {rows}"));
        t.window("finish", c);
        c.header(true);
        let rows: u32 = c.decode(true);
        check!(t);
        t.line(format!("rows {rows}"));
        t.window("finish2", c);
        t.rest(c);
        Some(())
    });

    run_case(&mut out, "d2", &fx.double, |t, c| {
        c.header(true);
        let rows: u32 = c.decode(true);
        check!(t);
        t.line(format!("rows {rows}"));
        t.rest(c);
        Some(())
    });

    for (tag, path) in [("t1", &fx.trailer64), ("t2", &fx.trailer8k)] {
        run_case(&mut out, tag, path, |t, c| {
            c.header(true);
            let rows: u32 = c.decode(true);
            check!(t);
            t.line(format!("rows {rows}"));
            t.window("finish", c);
            t.rest(c);
            Some(())
        });
    }

    run_case(&mut out, "a1", &fx.double, |t, c| {
        c.header(true);
        let rows: u32 = c.decode(true);
        check!(t);
        t.line(format!("rows {rows}"));
        let p: *mut c_void = c.ptr();
        // SAFETY: abort on a live object.
        unsafe { jpeg_abort_decompress(p) };
        t.window("abort", c);
        c.header(true);
        let rows: u32 = c.decode(true);
        check!(t);
        t.line(format!("rows {rows}"));
        Some(())
    });

    run_case(&mut out, "a2", &fx.trailer8k, |t, c| {
        c.header(true);
        let rows: u32 = c.decode(true);
        check!(t);
        t.line(format!("rows {rows}"));
        let p: *mut c_void = c.ptr();
        // SAFETY: the common-struct abort on a live decompressor.
        unsafe { jpeg_abort(p) };
        t.window("abort", c);
        t.rest(c);
        Some(())
    });

    run_case(&mut out, "h1", &fx.tables, |t, c| {
        let r: c_int = c.header(false);
        check!(t);
        t.line(format!("header {r}"));
        t.window("tables", c);
        let r: c_int = c.header(true);
        check!(t);
        t.line(format!("header {r}"));
        let rows: u32 = c.decode(true);
        check!(t);
        t.line(format!("rows {rows}"));
        t.window("finish", c);
        t.rest(c);
        Some(())
    });

    run_case(&mut out, "g1", &fx.single, |t, c| {
        let p: *mut c_void = c.ptr();
        // SAFETY: the installed fill driven through the ABI before any parse.
        unsafe {
            let fill = (*c.cinfo.src).fill_input_buffer.expect("fill installed");
            let _ = fill(p);
        }
        check!(t);
        t.window("fill", c);
        let r: c_int = c.header(true);
        check!(t);
        t.line(format!("header {r}"));
        let rows: u32 = c.decode(true);
        check!(t);
        t.line(format!("rows {rows}"));
        t.window("finish", c);
        Some(())
    });

    out
}

/// Byte-exact comparison that reports sizes and digests, not kilobytes of
/// decimal bytes.
fn assert_bytes(got: &[u8], expected: &[u8], what: &str) {
    assert!(
        got == expected,
        "{what}: got {} bytes (fnv {:08x}), expected {} bytes (fnv {:08x})",
        got.len(),
        fnv1a(got, FNV_BASIS),
        expected.len(),
        fnv1a(expected, FNV_BASIS)
    );
}

/// Issue #742 (P4-164 gaps 1 and 2): the window after finish, after an
/// abort that follows finish, after a tables-only header, and after a fill
/// served before the first header, compared verbatim against stock libjpeg.
#[test]
fn post_decode_source_window_matches_stock_libjpeg() {
    let Some(oracle) = helpers::build_classic_oracle("classic_source_window_oracle") else {
        eprintln!(
            "SKIP: no classic libjpeg development install found; set \
             LIBJPEG_TURBO_PREFIX to make this a hard failure."
        );
        return;
    };
    let fx: Fixtures = Fixtures::new("oracle");
    let c_trace: String = helpers::run_oracle(&oracle, &fx.args());
    let ours: String = our_trace(&fx);
    assert_eq!(
        ours, c_trace,
        "the stdio source window after a decode ends diverges from stock \
         libjpeg (P4-164, #742)"
    );
}

/// Issue #742 (P4-164 gap 1): after every site that drops the drained
/// source — finish, `jpeg_abort_decompress` and `jpeg_abort` (after finish,
/// after the header, after the last scanline), the tables-only return and
/// the table splice — the consumer idiom reads only live bytes, and they
/// are exactly the file's bytes after the datastream the shim consumed.
///
/// After finish that is stock's contract (pinned against the oracle above).
/// After a mid-image abort it is the shim's model: the drain read through the
/// EOI at `jpeg_read_header`, so the bytes after it are what is left, where
/// stock's window still sits inside the image (P4-164 gap 4). Under
/// AddressSanitizer a window left over freed memory is a report, not a
/// mismatch.
#[test]
fn consumer_idiom_reads_only_live_source_bytes() {
    let fx: Fixtures = Fixtures::new("idiom");
    let first_len: usize = FIRST.len();
    let double: Vec<u8> = [FIRST, SECOND].concat();

    // Finish: every file shape.
    for (path, expected) in [
        (&fx.single, &[][..]),
        (&fx.double, SECOND),
        (&fx.trailer64, &fx.trailer64_bytes[..]),
        (&fx.trailer8k, &fx.trailer8k_bytes[..]),
    ] {
        let mut c: Case = Case::open(path);
        assert_eq!(c.header(true), JPEG_HEADER_OK, "{path:?}: header");
        assert_eq!(c.decode(true), 149, "{path:?}: rows");
        assert!(!fired(), "{path:?}: decode failed");
        assert_bytes(
            &c.rest(),
            expected,
            &format!("{path:?}: bytes after finish"),
        );
    }

    // Aborts on the two-image file: after finish (both entry points), after
    // the header, after the last scanline without finish.
    type Abort = unsafe extern "C" fn(*mut c_void);
    for (stage, abort) in [
        ("finish+abort_decompress", jpeg_abort_decompress as Abort),
        ("finish+abort", jpeg_abort as Abort),
        ("header+abort_decompress", jpeg_abort_decompress as Abort),
        ("scanlines+abort", jpeg_abort as Abort),
    ] {
        let mut c: Case = Case::open(&fx.double);
        assert_eq!(c.header(true), JPEG_HEADER_OK, "{stage}: header");
        if stage.starts_with("finish") {
            assert_eq!(c.decode(true), 149, "{stage}: rows");
        } else if stage.starts_with("scanlines") {
            assert_eq!(c.decode(false), 149, "{stage}: rows");
        }
        assert!(!fired(), "{stage}: decode failed");
        let p: *mut c_void = c.ptr();
        // SAFETY: an abort on a live object.
        unsafe { abort(p) };
        assert_bytes(
            &c.rest(),
            &double[first_len..],
            &format!("{stage}: bytes after abort"),
        );
    }

    // A window the caller filled after the header is not over the drained
    // copy the decode reads, so finish and abort must leave it as the fill
    // published it. What the fill serves depends on the reader (here the 64
    // bytes the drain read past the EOI; stock, reading lazily, serves the
    // file's next chunk: P4-164 gap 4, #752), so the window is checked
    // against its own snapshot and against the file's tail, not against a
    // size.
    // The finish case is shim-only: stock's decode would go on to read the
    // filled bytes as entropy data.
    let trailer64_file: Vec<u8> = [FIRST, &fx.trailer64_bytes[..]].concat();
    for stage in ["fill+finish", "fill+abort_decompress"] {
        let mut c: Case = Case::open(&fx.trailer64);
        assert_eq!(c.header(true), JPEG_HEADER_OK, "{stage}: header");
        let p: *mut c_void = c.ptr();
        WARNED.with(|w| w.set(false));
        // SAFETY: an ABI-level fill, then the decode or abort, on a live
        // object.
        unsafe {
            let fill = (*c.cinfo.src).fill_input_buffer.expect("fill installed");
            assert_eq!(fill(p), 1, "{stage}: fill");
        }
        assert!(!fired(), "{stage}: fill failed");
        // A dry fill would warn and serve a fake EOI, which a finish or an
        // abort leaves alone just as well; the fill must serve real bytes,
        // the file's last ones, all of the trailer among them.
        assert!(
            !WARNED.with(|w| w.get()),
            "{stage}: the fill found the stream dry"
        );
        let filled: Vec<u8> = c.window();
        assert!(
            filled.len() >= fx.trailer64_bytes.len() && trailer64_file.ends_with(&filled),
            "{stage}: the fill served {} bytes that do not end the file with its trailer",
            filled.len()
        );
        if stage.ends_with("finish") {
            assert_eq!(c.decode(true), 149, "{stage}: rows");
            assert!(!fired(), "{stage}: decode failed");
        } else {
            // SAFETY: an abort on a live object.
            unsafe { jpeg_abort_decompress(p) };
        }
        assert_bytes(
            &c.window(),
            &filled,
            &format!("{stage}: the filled window after it"),
        );
    }

    // The tables-only return, then the splice of the abbreviated image.
    {
        let mut c: Case = Case::open(&fx.tables);
        assert_eq!(
            c.header(false),
            JPEG_HEADER_TABLES_ONLY,
            "tables-only header"
        );
        let after_tables: Vec<u8> = c.window();
        assert!(
            !after_tables.is_empty() && fx.abbreviated.starts_with(&after_tables),
            "window after the tables-only header is the abbreviated image's head \
             ({} bytes)",
            after_tables.len()
        );
        assert_eq!(c.header(true), JPEG_HEADER_OK, "abbreviated header");
        // The splice replaced the drained buffer; the window over it is read
        // in full here, so a stale one is a sanitizer report.
        let spliced: Vec<u8> = c.window();
        assert_eq!(
            spliced.get(spliced.len().saturating_sub(2)..),
            Some(&[0xFF, 0xD9][..]),
            "window after the splice ends at the image's EOI"
        );
        assert_eq!(c.decode(true), 149, "abbreviated rows");
        assert!(!fired(), "abbreviated decode failed");
        assert_bytes(&c.rest(), &[], "nothing after the abbreviated image");
    }
}

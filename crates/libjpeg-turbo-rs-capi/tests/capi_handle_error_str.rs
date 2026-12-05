//! The string `tj3GetErrorStr(handle)` / `tjGetErrorStr2(handle)` return for
//! a live handle's error.
//!
//! Upstream keeps each instance's message in `char errStr[JMSG_LENGTH_MAX]`
//! inside the instance (`turbojpeg.c:109`). Every write goes through
//! `SNPRINTF(this->errStr, JMSG_LENGTH_MAX, ...)` (`THROW`, `:279-283`) or
//! libjpeg's `format_message` (`:155`), which also stops at
//! `JMSG_LENGTH_MAX`, and `tj3GetErrorStr` returns that array after an
//! instance error (`:678-687`). A successful call never rewrites it: the
//! `GET_INSTANCE` family only clears `isInstanceError` (`:300-345`), and
//! `tj3Get` touches nothing (`:865`). So the pointer a caller gets for an
//! error is the same for every error on that handle, stays readable until
//! `tj3Destroy`, holds at most 199 bytes, and still reads the error after a
//! later successful call. Stock `tjbench` relies on that last part: its
//! `THROW_TJ` takes the string, calls `tj3Get(handle, TJPARAM_STOPONWARNING)`,
//! then prints the string it took (`tjbench.c:65-85`). Two handles do not
//! share the array.
//!
//! The tests compare addresses only on the first `tj3GetErrorStr` after an
//! error, and never require which string a getter returns once the handle has
//! no current error: upstream returns the thread's `errStr` there, and the
//! shim a static "No error" (P4-325). They check the shim's own wording
//! nowhere, so the same assertions would hold against stock.
//!
//! The API is called through the rlib, so the whole file runs under Miri, and
//! the capi Miri step in `.github/workflows/ci.yml` names it. Only Miri reads
//! through a pointer held across later calls (`read_held`): a native build
//! checks that the address did not move, and reads only strings the getter has
//! just returned.

use std::ffi::{c_char, c_int, c_void, CStr, CString};

use libjpeg_turbo_rs_capi::{
    tj3DecompressHeader, tj3Destroy, tj3Get, tj3GetErrorStr, tj3Init, tj3LoadImage8, tj3Set,
    tjGetErrorStr2,
};

/// `TJINIT_COMPRESS`.
const TJINIT_COMPRESS: c_int = 0;
/// `TJINIT_DECOMPRESS`.
const TJINIT_DECOMPRESS: c_int = 1;
/// `TJPARAM_STOPONWARNING`, the parameter `tjbench`'s `THROW_TJ` queries.
const TJPARAM_STOPONWARNING: c_int = 0;
/// `TJPARAM_QUALITY`, settable on a compressor.
const TJPARAM_QUALITY: c_int = 3;
/// No `TJPARAM` has this id, so `tj3Set` fails.
const UNKNOWN_PARAM: c_int = 9999;
/// `TJPF_UNKNOWN`: let the loader pick the file's own format.
const TJPF_UNKNOWN: c_int = -1;
/// `JMSG_LENGTH_MAX` (`jpeglib.h:792`): the size of upstream's `errStr`, so
/// the longest message it holds is 199 bytes plus the terminator.
const JMSG_LENGTH_MAX: usize = 200;

/// A handle that `tj3Destroy`s itself.
struct Handle(*mut c_void);

impl Handle {
    fn new(init_type: c_int) -> Self {
        let raw: *mut c_void = tj3Init(init_type);
        assert!(!raw.is_null(), "tj3Init({init_type}) failed");
        Self(raw)
    }

    /// `tj3GetErrorStr` on this handle, with its string copied out.
    fn error(&self) -> (*const c_char, String) {
        // SAFETY: `self.0` is a live handle; the string is copied before any
        // other call on it.
        let ptr: *const c_char = unsafe { tj3GetErrorStr(self.0) };
        assert!(!ptr.is_null(), "tj3GetErrorStr returned NULL");
        // SAFETY: as above.
        let text: String = unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .expect("UTF-8")
            .to_owned();
        (ptr, text)
    }

    /// Fail `tj3Set` with an id no parameter has.
    fn fail_set(&self) {
        // SAFETY: `self.0` is a live handle.
        assert_eq!(unsafe { tj3Set(self.0, UNKNOWN_PARAM, 0) }, -1);
    }

    /// Fail `tj3DecompressHeader` on bytes that are not a JPEG, a different
    /// failure from [`Handle::fail_set`]'s.
    fn fail_header(&self) {
        let not_a_jpeg: [u8; 16] = [0x42; 16];
        // SAFETY: `self.0` is a live handle and the buffer is 16 readable bytes.
        let result: c_int =
            unsafe { tj3DecompressHeader(self.0, not_a_jpeg.as_ptr(), not_a_jpeg.len()) };
        assert_eq!(result, -1, "16 bytes of 0x42 must not parse as a JPEG");
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: `self.0` came from `tj3Init` and is destroyed once, here.
        unsafe { tj3Destroy(self.0) };
    }
}

/// Read through `held`, a pointer an earlier `tj3GetErrorStr` returned.
///
/// Only Miri calls this between later calls on the handle. It interprets the
/// read rather than executing it, so it reports a `held` that was freed, or
/// invalidated by a reference formed since, instead of reading it. A native
/// build never reads a held pointer after a later call: a freed string's
/// address can be reused, so a native read could pass on a regression.
fn read_held(held: *const c_char) -> String {
    // SAFETY: this is the property under test: upstream's pointer stays
    // readable until `tj3Destroy`. Only Miri runs it after later calls.
    unsafe { CStr::from_ptr(held) }
        .to_str()
        .expect("UTF-8")
        .to_owned()
}

/// A pointer from `tj3GetErrorStr(handle)` is the one the next error on the
/// handle is written to, and reads it.
#[test]
fn held_pointer_follows_later_errors_on_the_handle() {
    let handle: Handle = Handle::new(TJINIT_COMPRESS);
    handle.fail_set();
    let (held, first): (*const c_char, String) = handle.error();

    handle.fail_header();
    // Miri reads `held` before the getter runs again, so an implementation
    // that refreshes the array only inside `tj3GetErrorStr` fails.
    let before_getter: Option<String> = if cfg!(miri) {
        Some(read_held(held))
    } else {
        None
    };
    let (current, second): (*const c_char, String) = handle.error();
    assert_eq!(
        current, held,
        "the second error must be written to the same array"
    );
    assert_ne!(second, first, "the array should hold the second error");
    if let Some(before_getter) = before_getter {
        assert_eq!(before_getter, second);
        // And after it, so a getter that invalidates pointers it returned
        // earlier while returning the same address fails too.
        assert_eq!(read_held(held), second);
    }
}

/// A pointer taken for an error keeps reading that error across later
/// successful calls on the handle, as upstream's does: stock `tjbench`'s
/// `THROW_TJ` takes the string, queries `TJPARAM_STOPONWARNING` with
/// `tj3Get`, then prints it (`tjbench.c:65-85`). A successful `tj3Set` is
/// included too, since upstream's entry points clear only the flag.
#[test]
fn held_pointer_keeps_the_error_across_successful_calls() {
    let handle: Handle = Handle::new(TJINIT_COMPRESS);
    handle.fail_set();
    let (held, first): (*const c_char, String) = handle.error();

    // SAFETY: `handle.0` is a live handle; both parameters are valid.
    let stop_on_warning: c_int = unsafe { tj3Get(handle.0, TJPARAM_STOPONWARNING) };
    assert!(stop_on_warning == 0 || stop_on_warning == 1);
    if cfg!(miri) {
        assert_eq!(
            read_held(held),
            first,
            "tj3Get must leave the text a held pointer reads, as tjbench expects"
        );
    }
    // SAFETY: as above; quality 75 is valid on a compressor.
    assert_eq!(unsafe { tj3Set(handle.0, TJPARAM_QUALITY, 75) }, 0);
    if cfg!(miri) {
        assert_eq!(
            read_held(held),
            first,
            "a successful call must leave the text a held pointer reads"
        );
    }

    // Natively: the next error still goes to the same array.
    handle.fail_header();
    let (current, _): (*const c_char, String) = handle.error();
    assert_eq!(
        current, held,
        "the array must not move across the successful calls"
    );
}

/// `tjGetErrorStr2(handle)` is `tj3GetErrorStr(handle)` under another name
/// (`turbojpeg.c:690-693`): the same array, which a later error rewrites.
#[test]
fn tj_get_error_str2_returns_the_handle_buffer() {
    let handle: Handle = Handle::new(TJINIT_DECOMPRESS);
    handle.fail_header();
    // SAFETY: `handle.0` is live.
    let legacy_held: *const c_char = unsafe { tjGetErrorStr2(handle.0) };
    assert!(!legacy_held.is_null());
    // Read straight after the getter returned it, before any other call.
    let first: String = read_held(legacy_held);

    handle.fail_set();
    let before_getter: Option<String> = if cfg!(miri) {
        Some(read_held(legacy_held))
    } else {
        None
    };
    let (current, second): (*const c_char, String) = handle.error();
    assert_eq!(
        current, legacy_held,
        "both names must return the same array"
    );
    assert_ne!(second, first);
    if let Some(before_getter) = before_getter {
        assert_eq!(before_getter, second);
    }
}

/// Each handle has its own array, as each upstream instance has its own
/// `errStr`: compared on the first read after each handle's error.
#[test]
fn each_handle_keeps_its_own_message() {
    let one: Handle = Handle::new(TJINIT_COMPRESS);
    let other: Handle = Handle::new(TJINIT_COMPRESS);

    one.fail_set();
    let (one_ptr, one_text): (*const c_char, String) = one.error();
    other.fail_header();
    let (other_ptr, other_text): (*const c_char, String) = other.error();

    assert_ne!(one_ptr, other_ptr, "two handles must not share an array");
    assert_ne!(one_text, other_text);
    if cfg!(miri) {
        assert_eq!(
            read_held(one_ptr),
            one_text,
            "an error on one handle must leave the other's text"
        );
    }
}

/// A handle message never exceeds upstream's buffer, and a shorter message
/// written after a longer one ends at its own terminator.
///
/// The shim's load error quotes the path, so the long missing path makes the
/// message longer than the buffer and this checks the cut through the public
/// API (it was 346 bytes before the array). Stock's message does not quote
/// the path, and the same assertions hold for it. The exact cut rules (UTF-8
/// boundary, NUL replacement) are pinned on controlled input by the unit tests
/// in `error_str.rs`. Opening the path needs Miri's isolation off, as the CI
/// Miri step runs this file.
#[test]
fn long_handle_message_fits_the_buffer() {
    let path_component: String = "e".repeat(60);
    let mut missing_path: String = String::from("/nonexistent-tj3-errstr");
    for _ in 0..4 {
        missing_path.push('/');
        missing_path.push_str(&path_component);
    }
    missing_path.push_str("/missing.ppm");
    let missing_path_c: CString = CString::new(missing_path).expect("no NUL in path");

    let handle: Handle = Handle::new(TJINIT_COMPRESS);
    let mut width: c_int = 0;
    let mut height: c_int = 0;
    let mut pixel_format: c_int = TJPF_UNKNOWN;
    // SAFETY: `handle.0` is live, the path is NUL-terminated, the out-params
    // are valid `c_int`s.
    let loaded: *mut u8 = unsafe {
        tj3LoadImage8(
            handle.0,
            missing_path_c.as_ptr(),
            &mut width,
            1,
            &mut height,
            &mut pixel_format,
        )
    };
    assert!(loaded.is_null(), "a missing file must not load");
    let (long_ptr, long_text): (*const c_char, String) = handle.error();
    assert!(
        long_text.len() < JMSG_LENGTH_MAX,
        "a handle message must fit upstream's buffer, got {} bytes",
        long_text.len()
    );

    handle.fail_set();
    let (short_ptr, short_text): (*const c_char, String) = handle.error();
    assert_eq!(short_ptr, long_ptr);
    assert!(
        !short_text.contains(&path_component),
        "the shorter message must end at its own terminator, got {short_text:?}"
    );
}

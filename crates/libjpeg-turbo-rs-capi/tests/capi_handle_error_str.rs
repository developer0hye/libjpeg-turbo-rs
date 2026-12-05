//! The string `tj3GetErrorStr(handle)` / `tjGetErrorStr2(handle)` return for
//! a live handle.
//!
//! Upstream keeps each instance's message in `char errStr[JMSG_LENGTH_MAX]`
//! inside the instance (`turbojpeg.c:109`). Every write goes through
//! `SNPRINTF(this->errStr, JMSG_LENGTH_MAX, ...)` (`THROW`, `:279-283`) or
//! libjpeg's `format_message` (`:155`), which also stops at
//! `JMSG_LENGTH_MAX`, and `tj3GetErrorStr` returns that array (`:678-687`).
//! So the pointer a caller gets is the same on every call for one handle,
//! stays readable until `tj3Destroy`, and reads the handle's latest message,
//! which is at most 199 bytes. Two handles do not share it.
//!
//! The shim used to store the message as a `CString` rebuilt on every update,
//! so the address moved with each call on the handle, and a message was not
//! cut.
//!
//! The API is called through the rlib, so the whole file runs under Miri, and
//! the capi Miri step in `.github/workflows/ci.yml` names it. Only Miri reads
//! through a pointer held across later calls: a native build checks that the
//! address did not move and reads the string the getter returns now
//! (`read_through_held`).

use std::ffi::{c_char, c_int, c_void, CStr, CString};

use libjpeg_turbo_rs_capi::{
    tj3DecompressHeader, tj3Destroy, tj3GetErrorStr, tj3Init, tj3LoadImage8, tj3Set, tjGetErrorStr2,
};

/// `TJINIT_COMPRESS`.
const TJINIT_COMPRESS: c_int = 0;
/// `TJINIT_DECOMPRESS`.
const TJINIT_DECOMPRESS: c_int = 1;
/// `TJPARAM_QUALITY`, settable on a compressor.
const TJPARAM_QUALITY: c_int = 3;
/// No `TJPARAM` has this id, so `tj3Set` fails with a message naming it.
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

    /// The handle's current message, copied out.
    fn message(&self) -> String {
        // SAFETY: `self.0` is a live handle; the string is copied before any
        // other call on it.
        unsafe { CStr::from_ptr(tj3GetErrorStr(self.0)) }
            .to_str()
            .expect("UTF-8")
            .to_owned()
    }

    /// Fail `tj3Set` with an id no parameter has.
    fn fail_set(&self) {
        // SAFETY: `self.0` is a live handle.
        assert_eq!(unsafe { tj3Set(self.0, UNKNOWN_PARAM, 0) }, -1);
    }

    /// Fail `tj3DecompressHeader` on bytes that are not a JPEG, so its message
    /// differs from [`Handle::fail_set`]'s.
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

/// Read the message through `held`, a pointer an earlier
/// `tj3GetErrorStr(handle)` returned, and check that it is still the buffer
/// the call returns now.
///
/// Miri reads through `held` twice: before the getter runs again, so an
/// implementation that refreshes the buffer only inside `tj3GetErrorStr`
/// fails, and after it, so a getter that hands back the same address while
/// invalidating pointers it returned earlier fails too. A native build checks
/// the address only and reads the string the getter returns now: an equal
/// address alone does not show that `held` was never invalidated in between,
/// so only the Miri run checks that.
fn read_through_held(handle: &Handle, held: *const c_char) -> String {
    // SAFETY (both reads of `held`): this is the property under test:
    // upstream's pointer stays readable until `tj3Destroy`. Only Miri runs
    // them, and reports an invalid `held` instead of reading it.
    let read_held = || -> String {
        unsafe { CStr::from_ptr(held) }
            .to_str()
            .expect("UTF-8")
            .to_owned()
    };
    let before_getter: Option<String> = if cfg!(miri) { Some(read_held()) } else { None };
    // SAFETY: `handle.0` is live.
    let current: *const c_char = unsafe { tj3GetErrorStr(handle.0) };
    assert_eq!(
        current, held,
        "tj3GetErrorStr(handle) must keep returning the handle's one buffer"
    );
    match before_getter {
        Some(before_getter) => {
            assert_eq!(
                read_held(),
                before_getter,
                "the held pointer must read the same message after the getter runs"
            );
            before_getter
        }
        // SAFETY: `current` is the string just returned, and nothing has run
        // since.
        None => unsafe { CStr::from_ptr(current) }
            .to_str()
            .expect("UTF-8")
            .to_owned(),
    }
}

/// A pointer from `tj3GetErrorStr(handle)` keeps reading the handle's latest
/// message across a second failing call and a successful one, as upstream's
/// per-instance `errStr` does.
#[test]
fn held_pointer_follows_later_calls_on_the_handle() {
    let handle: Handle = Handle::new(TJINIT_COMPRESS);
    handle.fail_set();
    // SAFETY: `handle.0` is live.
    let held: *const c_char = unsafe { tj3GetErrorStr(handle.0) };
    assert!(!held.is_null());
    // Copy the first message out, so no `&CStr` borrows the buffer while the
    // next call writes it.
    // SAFETY: `held` is the string just returned, and nothing has run since.
    let first: String = unsafe { CStr::from_ptr(held) }
        .to_str()
        .expect("UTF-8")
        .to_owned();
    assert!(
        first.contains("9999"),
        "the first message should name the unknown parameter, got {first:?}"
    );

    handle.fail_header();
    let after_second_error: String = read_through_held(&handle, held);
    assert_eq!(after_second_error, handle.message());
    assert_ne!(
        after_second_error, first,
        "the held pointer should read the second error"
    );

    // A successful call resets the message; the pointer still follows it.
    // SAFETY: `handle.0` is a live compressor; quality 75 is valid.
    assert_eq!(unsafe { tj3Set(handle.0, TJPARAM_QUALITY, 75) }, 0);
    let after_success: String = read_through_held(&handle, held);
    assert_eq!(after_success, handle.message());
    assert_ne!(
        after_success, after_second_error,
        "the held pointer should read the text the successful call left"
    );
}

/// `tjGetErrorStr2(handle)` is `tj3GetErrorStr(handle)` under another name
/// (`turbojpeg.c:690-693`): the same buffer.
#[test]
fn tj_get_error_str2_returns_the_handle_buffer() {
    let handle: Handle = Handle::new(TJINIT_DECOMPRESS);
    handle.fail_header();
    // SAFETY: `handle.0` is live.
    let legacy_held: *const c_char = unsafe { tjGetErrorStr2(handle.0) };
    assert!(!legacy_held.is_null());

    handle.fail_set();
    let through_legacy: String = read_through_held(&handle, legacy_held);
    assert!(
        through_legacy.contains("9999"),
        "the legacy pointer should read the later error, got {through_legacy:?}"
    );
}

/// Each handle has its own message, as each upstream instance has its own
/// `errStr`: an error on one leaves the other's untouched.
#[test]
fn each_handle_keeps_its_own_message() {
    let failing: Handle = Handle::new(TJINIT_COMPRESS);
    let quiet: Handle = Handle::new(TJINIT_COMPRESS);
    let quiet_before: String = quiet.message();

    failing.fail_set();

    assert!(failing.message().contains("9999"));
    assert_eq!(quiet.message(), quiet_before);
    // SAFETY: both handles are live.
    let (failing_ptr, quiet_ptr): (*const c_char, *const c_char) =
        unsafe { (tj3GetErrorStr(failing.0), tj3GetErrorStr(quiet.0)) };
    assert_ne!(
        failing_ptr, quiet_ptr,
        "two handles must not share a buffer"
    );
}

/// A handle message longer than upstream's buffer is cut to 199 bytes and
/// terminated, as `SNPRINTF(this->errStr, JMSG_LENGTH_MAX, ...)` cuts it, and
/// a later shorter message ends at its own terminator.
///
/// The long message comes from `tj3LoadImage8` on a missing path well over
/// 200 bytes, which the message quotes. Opening the path needs Miri's
/// isolation off, as the CI Miri step runs this file.
#[test]
fn long_handle_message_is_cut_to_the_buffer() {
    let mut missing_path: String = String::from("/nonexistent-tj3-errstr");
    for _ in 0..4 {
        missing_path.push('/');
        missing_path.push_str(&"e".repeat(60));
    }
    missing_path.push_str("/missing.ppm");
    let missing_path_c: CString = CString::new(missing_path.clone()).expect("no NUL in path");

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

    let cut: String = handle.message();
    assert_eq!(
        cut.len(),
        JMSG_LENGTH_MAX - 1,
        "a message longer than upstream's buffer must be cut to 199 bytes, got {cut:?}"
    );
    assert!(
        missing_path.starts_with(&cut[cut.find('/').expect("the message quotes the path")..]),
        "the cut message must be a prefix of the full one, got {cut:?}"
    );

    handle.fail_set();
    let short: String = handle.message();
    assert!(short.len() < 64, "got {short:?}");
    assert!(
        short.contains("9999"),
        "the shorter message must end at its own terminator, got {short:?}"
    );
}

//! P4-301 (#734): the string `tj3GetErrorStr(NULL)` / `tjGetErrorStr2(NULL)`
//! return.
//!
//! Upstream keeps it in `static THREAD_LOCAL char errStr[JMSG_LENGTH_MAX]`
//! (`turbojpeg.c:63`), written by `THROWG` (`:254-257`) and returned by
//! `tj3GetErrorStr` when there is no instance error (`:678-687`). The pointer is
//! the address of that per-thread array, so it never dangles while its thread
//! lives: a later error only changes what it reads. Each thread sees only its
//! own errors, and a thread that never failed reads "No error".
//!
//! The shim kept the string in one process-global `Mutex<Option<CString>>` and
//! returned the `CString`'s address after unlocking. The next no-handle error,
//! on any thread, replaced and freed it. So a held pointer read freed memory,
//! and one test thread's message showed up in another's, which is how
//! `legacy_aliases::tj_load_image_reports_error_for_missing_file` flaked.
//!
//! The API is called through the rlib, not `dlopen`, so the whole file runs
//! under Miri. The capi Miri step in `.github/workflows/ci.yml` names it. That
//! is what reports a read of freed memory as such. On a normal build a freed
//! allocation may still hold the old bytes, so the pointer-equality assertion
//! is what fails there.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::{Arc, Barrier};
use std::thread;

use libjpeg_turbo_rs_capi::{
    tj3Destroy, tj3GetErrorStr, tj3Init, tj3LoadImage8, tj3YUVPlaneHeight, tj3YUVPlaneWidth,
    tjGetErrorStr2, tjLoadImage,
};

const TJSAMP_420: c_int = 2;
/// `TJINIT_COMPRESS`, the handle upstream's `tjLoadImage` creates
/// (`turbojpeg.c:3174`).
const TJINIT_COMPRESS: c_int = 0;
/// `TJPF_UNKNOWN`: let the loader pick the file's own format.
const TJPF_UNKNOWN: c_int = -1;
/// `JMSG_LENGTH_MAX` (`jpeglib.h:792`): the size of upstream's `errStr`, so
/// the longest message it holds is 199 bytes plus the terminator.
const JMSG_LENGTH_MAX: usize = 200;

/// The calling thread's no-handle error string, copied out.
fn no_handle_message() -> String {
    // SAFETY: a NULL handle is the documented way to ask for the no-handle
    // error; the result is a NUL-terminated string, read before any other
    // call on this thread.
    let ptr: *const c_char = unsafe { tj3GetErrorStr(std::ptr::null_mut()) };
    assert!(!ptr.is_null(), "tj3GetErrorStr(NULL) returned NULL");
    // SAFETY: as above.
    unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("no-handle error string is UTF-8")
        .to_owned()
}

/// Fail a no-handle call with a componentID that no subsampling has.
fn fail_plane_width() {
    assert_eq!(tj3YUVPlaneWidth(5, 64, TJSAMP_420), 0);
}

/// Fail a different no-handle call, so its message differs from
/// [`fail_plane_width`]'s.
fn fail_plane_height() {
    assert_eq!(tj3YUVPlaneHeight(0, 0, TJSAMP_420), 0);
}

/// A pointer from `tj3GetErrorStr(NULL)` is still readable after a second
/// failing no-handle call on the same thread, and reads the second message, as
/// upstream's per-thread array does.
#[test]
fn held_pointer_survives_a_second_no_handle_error() {
    fail_plane_width();
    // SAFETY: NULL handle, as in `no_handle_message`.
    let held: *const c_char = unsafe { tj3GetErrorStr(std::ptr::null_mut()) };
    assert!(!held.is_null());
    // Copy the first message out, so no `&CStr` borrows the buffer while the
    // next call writes it.
    // SAFETY: `held` is the string just returned, and nothing has run since.
    let first: String = unsafe { CStr::from_ptr(held) }
        .to_str()
        .expect("UTF-8")
        .to_owned();
    assert!(
        first.contains("tj3YUVPlaneWidth"),
        "first no-handle error should name tj3YUVPlaneWidth, got {first:?}"
    );

    fail_plane_height();

    // Read through the pointer held across the second error. Before the fix
    // the second error freed the string `held` points into, so Miri (and ASan)
    // report this read.
    // SAFETY: this is the property under test: upstream's pointer stays valid
    // for the thread's lifetime.
    let through_held: String = unsafe { CStr::from_ptr(held) }
        .to_str()
        .expect("UTF-8")
        .to_owned();
    // SAFETY: NULL handle, as in `no_handle_message`.
    let current: *const c_char = unsafe { tj3GetErrorStr(std::ptr::null_mut()) };
    assert_eq!(
        current, held,
        "tj3GetErrorStr(NULL) must keep returning the same per-thread buffer"
    );
    assert_eq!(through_held, no_handle_message());
    assert!(
        through_held.contains("tj3YUVPlaneHeight"),
        "the held pointer should read the second error, got {through_held:?}"
    );
}

/// `tjGetErrorStr2(NULL)` is upstream's `tj3GetErrorStr(NULL)` under another
/// name (`turbojpeg.c:690-693`), so both return the same buffer.
#[test]
fn tj_get_error_str2_null_returns_the_same_buffer() {
    fail_plane_width();
    // SAFETY: NULL handles, the documented no-handle query.
    let (legacy, current) = unsafe {
        (
            tjGetErrorStr2(std::ptr::null_mut()),
            tj3GetErrorStr(std::ptr::null_mut()),
        )
    };
    assert_eq!(legacy, current);
}

/// One thread's no-handle error never shows in another thread's
/// `tj3GetErrorStr(NULL)`, and a thread that has not failed reads "No error",
/// upstream's initial `errStr`. The barrier orders the two failures, so the
/// result does not depend on scheduling: thread A fails first, then thread B
/// fails, then both read.
#[test]
fn no_handle_errors_stay_on_the_thread_that_raised_them() {
    let barrier: Arc<Barrier> = Arc::new(Barrier::new(2));

    let barrier_a: Arc<Barrier> = Arc::clone(&barrier);
    let thread_a = thread::spawn(move || -> String {
        fail_plane_width();
        barrier_a.wait(); // A has failed.
        barrier_a.wait(); // B has failed.
        no_handle_message()
    });

    let barrier_b: Arc<Barrier> = Arc::clone(&barrier);
    let thread_b = thread::spawn(move || -> String {
        barrier_b.wait(); // A has failed.
        fail_plane_height();
        barrier_b.wait(); // B has failed.
        no_handle_message()
    });

    let message_a: String = thread_a.join().expect("thread A");
    let message_b: String = thread_b.join().expect("thread B");
    assert!(
        message_a.contains("tj3YUVPlaneWidth"),
        "thread A must read its own error, not thread B's; got {message_a:?}"
    );
    assert!(
        message_b.contains("tj3YUVPlaneHeight"),
        "thread B must read its own error; got {message_b:?}"
    );

    // A thread spawned after both failures has raised nothing.
    let fresh: String = thread::spawn(no_handle_message)
        .join()
        .expect("fresh thread");
    assert_eq!(fresh, "No error");
}

/// A message longer than upstream's buffer is cut to `JMSG_LENGTH_MAX - 1`
/// bytes, as `SNPRINTF(errStr, JMSG_LENGTH_MAX, ...)` cuts it, and a shorter
/// message written afterwards is terminated rather than followed by the tail
/// of the long one.
///
/// The long message comes from the legacy handle-less `tjLoadImage`, which
/// copies its temporary handle's error into the no-handle string. The shim's
/// load error names the path, so a long missing path makes a long message. The
/// handle-based `tj3LoadImage8` with the same path gives the full text to
/// compare against.
#[test]
fn long_message_is_cut_to_the_buffer_and_a_shorter_one_is_terminated() {
    let mut missing_path: String = String::from("/nonexistent-p4-301");
    for _ in 0..4 {
        missing_path.push('/');
        missing_path.push_str(&"d".repeat(60));
    }
    missing_path.push_str("/missing.ppm");
    let missing_path_c: std::ffi::CString =
        std::ffi::CString::new(missing_path.clone()).expect("no NUL in path");

    let mut width: c_int = 0;
    let mut height: c_int = 0;
    let mut pixel_format: c_int = TJPF_UNKNOWN;

    // The full message, from a handle the test owns.
    let handle: *mut c_void = tj3Init(TJINIT_COMPRESS);
    assert!(!handle.is_null());
    // SAFETY: `handle` is live, the path is NUL-terminated, the out-params are
    // valid `c_int`s.
    let loaded: *mut u8 = unsafe {
        tj3LoadImage8(
            handle,
            missing_path_c.as_ptr(),
            &mut width,
            1,
            &mut height,
            &mut pixel_format,
        )
    };
    assert!(loaded.is_null(), "a missing file must not load");
    // SAFETY: `handle` is live; the string is copied before the destroy.
    let full: String = unsafe { CStr::from_ptr(tj3GetErrorStr(handle)) }
        .to_str()
        .expect("UTF-8")
        .to_owned();
    // SAFETY: `handle` came from `tj3Init` and is destroyed once.
    unsafe { tj3Destroy(handle) };
    assert!(
        full.len() >= JMSG_LENGTH_MAX && full.contains(&missing_path),
        "the handle's message must name the whole path and not fit the buffer, \
         got {} bytes: {full:?}",
        full.len()
    );

    // The same failure through the handle-less legacy call.
    pixel_format = TJPF_UNKNOWN;
    // SAFETY: as above, with no handle.
    let loaded: *mut u8 = unsafe {
        tjLoadImage(
            missing_path_c.as_ptr(),
            &mut width,
            1,
            &mut height,
            &mut pixel_format,
            0,
        )
    };
    assert!(loaded.is_null(), "a missing file must not load");
    let cut: String = no_handle_message();
    assert_eq!(cut.len(), JMSG_LENGTH_MAX - 1);
    assert_eq!(cut, full[..JMSG_LENGTH_MAX - 1]);

    fail_plane_width();
    let short: String = no_handle_message();
    assert!(
        short.starts_with("tj3YUVPlaneWidth") && !short.contains("nonexistent-p4-301"),
        "the shorter message must end at its own terminator, got {short:?}"
    );
}

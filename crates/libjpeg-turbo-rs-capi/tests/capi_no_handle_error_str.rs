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
//! is what reports a read of freed memory as such. A normal build cannot see
//! that read, so there the held-pointer tests check the address only and never
//! read through the held pointer after the later error; a regression fails the
//! pointer-equality assertion (`read_through_held`).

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

/// Read the message through `held`, a pointer an earlier
/// `tj3GetErrorStr(NULL)` returned on this thread, and check that it is still
/// the buffer the call returns now.
///
/// On regressed code `held` points at freed memory, so only Miri reads through
/// it. Miri interprets the read rather than executing it and reports a read of
/// freed memory as such. It reads `held` twice: before the getter runs again,
/// so an implementation that brought the buffer up to date only inside
/// `tj3GetErrorStr` fails, and after it, so a getter that invalidates pointers
/// it handed out earlier while returning the same address fails too.
///
/// A native build checks the address only, and reads through the pointer the
/// getter returns now. Equal addresses do not prove `held` is still the same
/// allocation, since a freed string's address can be reused, so the test never
/// reads through `held` there, and only the Miri run catches those two
/// regressions.
fn read_through_held(held: *const c_char) -> String {
    // SAFETY (both reads of `held`): this is the property under test:
    // upstream's pointer stays valid for the thread's lifetime. Only Miri runs
    // them, and reports a dangling `held` instead of reading it.
    let read_held = || -> String {
        unsafe { CStr::from_ptr(held) }
            .to_str()
            .expect("UTF-8")
            .to_owned()
    };
    let before_getter: Option<String> = if cfg!(miri) { Some(read_held()) } else { None };
    // SAFETY: NULL handle, as in `no_handle_message`.
    let current: *const c_char = unsafe { tj3GetErrorStr(std::ptr::null_mut()) };
    assert_eq!(
        current, held,
        "tj3GetErrorStr(NULL) must keep returning the same per-thread buffer"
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

    // Read through the pointer held across the second error (under Miri;
    // natively, check its address). Before the fix the second error freed the
    // string `held` points into.
    let through_held: String = read_through_held(held);
    assert_eq!(through_held, no_handle_message());
    assert!(
        through_held.contains("tj3YUVPlaneHeight"),
        "the held pointer should read the second error, got {through_held:?}"
    );
}

/// `tjGetErrorStr2(NULL)` is upstream's `tj3GetErrorStr(NULL)` under another
/// name (`turbojpeg.c:690-693`): the same per-thread buffer, so a pointer from
/// the legacy name also survives a later no-handle error and reads it.
#[test]
fn tj_get_error_str2_null_returns_the_same_buffer() {
    fail_plane_width();
    // SAFETY: NULL handle, the documented no-handle query.
    let legacy_held: *const c_char = unsafe { tjGetErrorStr2(std::ptr::null_mut()) };
    assert!(!legacy_held.is_null());

    fail_plane_height();

    let through_legacy: String = read_through_held(legacy_held);
    assert_eq!(through_legacy, no_handle_message());
    assert!(
        through_legacy.contains("tj3YUVPlaneHeight"),
        "the legacy pointer should read the later error, got {through_legacy:?}"
    );
}

/// One thread's no-handle error never shows in another thread's
/// `tj3GetErrorStr(NULL)`, and a thread that has not failed reads "No error",
/// upstream's initial `errStr`. The barrier orders the two failures, so the
/// result does not depend on scheduling: thread A fails first, then thread B
/// fails, then both read.
///
/// The workers assert nothing before their second `wait`. Each returns its
/// call's result with its message, and the checks run after both joins: a
/// worker that panicked before its second `wait` would leave the other blocked
/// forever.
#[test]
fn no_handle_errors_stay_on_the_thread_that_raised_them() {
    let barrier: Arc<Barrier> = Arc::new(Barrier::new(2));

    let barrier_a: Arc<Barrier> = Arc::clone(&barrier);
    let thread_a = thread::spawn(move || -> (c_int, String) {
        let result: c_int = tj3YUVPlaneWidth(5, 64, TJSAMP_420);
        barrier_a.wait(); // A has failed.
        barrier_a.wait(); // B has failed.
        (result, no_handle_message())
    });

    let barrier_b: Arc<Barrier> = Arc::clone(&barrier);
    let thread_b = thread::spawn(move || -> (c_int, String) {
        barrier_b.wait(); // A has failed.
        let result: c_int = tj3YUVPlaneHeight(0, 0, TJSAMP_420);
        barrier_b.wait(); // B has failed.
        (result, no_handle_message())
    });

    let (result_a, message_a): (c_int, String) = thread_a.join().expect("thread A");
    let (result_b, message_b): (c_int, String) = thread_b.join().expect("thread B");
    assert_eq!(result_a, 0, "thread A's call must fail");
    assert_eq!(result_b, 0, "thread B's call must fail");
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

/// `tjLoadImage` has no handle to report through, so it copies its temporary
/// handle's error into the calling thread's no-handle string before destroying
/// the handle. The copy holds at most `JMSG_LENGTH_MAX - 1` bytes, as
/// upstream's `SNPRINTF(errStr, JMSG_LENGTH_MAX, ...)` does, and is the longest
/// prefix of the handle's own message that fits; a shorter message written
/// afterwards ends at its own terminator rather than running into the tail of
/// the long one.
///
/// The shim's load error names the path, so the long missing path below makes
/// a message longer than the buffer. The test requires that, so it cannot pass
/// without seeing the cut; upstream's message does not name the path, and a
/// shim that stopped naming it would need another way to make a long message.
/// The cut lands in the ASCII path, so the character-boundary rule is pinned
/// only by the unit tests in `bufsize.rs`, where the input is controlled.
#[test]
fn long_message_is_cut_to_the_buffer_and_a_shorter_one_is_terminated() {
    let mut missing_path: String = String::from("/nonexistent-p4-301");
    for _ in 0..4 {
        missing_path.push('/');
        missing_path.push_str(&"d".repeat(60));
    }
    missing_path.push_str("/missing.ppm");
    let missing_path_c: std::ffi::CString =
        std::ffi::CString::new(missing_path).expect("no NUL in path");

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
        full.len() >= JMSG_LENGTH_MAX,
        "the load error must be longer than the buffer for this test to see \
         the cut; got {} bytes: {full:?}",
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
    assert!(
        cut.len() < JMSG_LENGTH_MAX,
        "the no-handle string must fit upstream's buffer, got {} bytes",
        cut.len()
    );
    // The longest prefix of `full` that fits, ending on a character boundary
    // so a multi-byte character is dropped whole rather than split.
    let mut expected_length: usize = full.len().min(JMSG_LENGTH_MAX - 1);
    while !full.is_char_boundary(expected_length) {
        expected_length -= 1;
    }
    assert_eq!(
        cut,
        &full[..expected_length],
        "the no-handle string must be the handle's message, cut to the buffer"
    );

    // The exact text `tj3YUVPlaneWidth` records, read on a thread whose buffer
    // held only "No error" before.
    let expected_short: String = thread::spawn(|| {
        let result: c_int = tj3YUVPlaneWidth(5, 64, TJSAMP_420);
        (result, no_handle_message())
    })
    .join()
    .map(|(result, message): (c_int, String)| {
        assert_eq!(result, 0);
        message
    })
    .expect("reference thread");

    fail_plane_width();
    assert_eq!(
        no_handle_message(),
        expected_short,
        "the shorter message must end at its own terminator"
    );
}

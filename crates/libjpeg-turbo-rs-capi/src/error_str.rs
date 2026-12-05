//! Fixed-size TurboJPEG error strings, as upstream's `errStr` arrays.
//!
//! Upstream writes every TurboJPEG message with
//! `SNPRINTF(<array>, JMSG_LENGTH_MAX, ...)` into a fixed
//! `char[JMSG_LENGTH_MAX]`: one per thread for handle-less calls
//! (`turbojpeg.c:63`) and one inside each instance (`turbojpeg.c:109`).
//! `tj3GetErrorStr` returns an array's address, so the address a caller holds
//! stays put while the array lives, and a later error only rewrites its bytes.
//!
//! [`write_message`] is that `SNPRINTF`. [`InstanceErrorStr`] is the instance
//! array. The per-thread array is `bufsize.rs`'s `NO_HANDLE_ERROR`.
//! [`no_current_error_ptr`] is what a live handle with no current error
//! returns.

use std::cell::UnsafeCell;
use std::ffi::{c_char, CStr};
use std::ptr::NonNull;

/// `JMSG_LENGTH_MAX` (`jpeglib.h:792`): the size of upstream's `errStr`
/// arrays, so the longest message one holds is 199 bytes plus the terminator.
pub(crate) const JMSG_LENGTH_MAX: usize = 200;

/// Upstream's message before anything has failed.
pub(crate) const NO_ERROR: &str = "No error";

/// A `JMSG_LENGTH_MAX` array holding [`NO_ERROR`] and its terminator: what
/// upstream's `errStr` arrays start as.
pub(crate) const fn no_error_array() -> [u8; JMSG_LENGTH_MAX] {
    let bytes: &[u8] = NO_ERROR.as_bytes();
    let mut array: [u8; JMSG_LENGTH_MAX] = [0; JMSG_LENGTH_MAX];
    let mut index: usize = 0;
    while index < bytes.len() {
        array[index] = bytes[index];
        index += 1;
    }
    array
}

std::thread_local! {
    /// What `tj3GetErrorStr(handle)` returns while the handle has no current
    /// error: a writable "No error", one per thread.
    ///
    /// Upstream returns the calling thread's `errStr` there (`turbojpeg.c:63`,
    /// `:686`), a writable `char[JMSG_LENGTH_MAX]`, and declares the result
    /// `char *` (`turbojpeg.h:1305`), so a C caller may edit the string in
    /// place, for example to cut a trailing newline. A string literal would
    /// fault on that. It is not the handle's own array, which keeps the last
    /// error for a pointer taken before the success, nor the no-handle array,
    /// whose text can differ (P4-330).
    ///
    /// It reads "No error" until a C caller changes it, as upstream's thread
    /// array keeps a caller's edit. The library writes it only in `tjDestroy`
    /// ([`reset_no_current_error`]), as upstream's `tjDestroy` resets the
    /// thread's `errStr` (`turbojpeg.c:668`), so an edit does not reach a
    /// handle created after it. No `Drop` and a `const` initializer, like
    /// `bufsize.rs`'s `NO_HANDLE_ERROR`, so the address is the same on every
    /// call from one thread and stays valid until the thread exits.
    static NO_CURRENT_ERROR: UnsafeCell<[u8; JMSG_LENGTH_MAX]> =
        const { UnsafeCell::new(no_error_array()) };
}

/// The calling thread's `NO_CURRENT_ERROR` array: what `tj3GetErrorStr`
/// returns for a live handle with no current error, and on a caught panic.
pub(crate) fn no_current_error_ptr() -> *const c_char {
    NO_CURRENT_ERROR
        .with(|cell: &UnsafeCell<[u8; JMSG_LENGTH_MAX]>| cell.get().cast::<c_char>().cast_const())
}

/// Rewrite the calling thread's `NO_CURRENT_ERROR` array to "No error", undoing
/// a caller's edit, as upstream's `tjDestroy` does to the thread's `errStr`
/// (`turbojpeg.c:668`).
pub(crate) fn reset_no_current_error() {
    NO_CURRENT_ERROR.with(|cell: &UnsafeCell<[u8; JMSG_LENGTH_MAX]>| {
        // SAFETY: the array is this thread's, `JMSG_LENGTH_MAX` bytes, and
        // lives until the thread exits. The crate forms no reference to it:
        // `no_current_error_ptr` hands out the raw pointer, and this writes
        // through the same raw pointer, so a pointer a caller holds stays
        // valid. A caller on this thread is inside `tjDestroy`, so it is not
        // reading; one that passed the pointer to another thread must not
        // read it there during a call, as `tj3GetErrorStr` states and as
        // upstream's `errStr` requires.
        unsafe { write_message(cell.get().cast::<u8>(), NO_ERROR) };
    });
}

/// Write `msg` into the `JMSG_LENGTH_MAX`-byte array at `buffer`, as
/// `SNPRINTF(buffer, JMSG_LENGTH_MAX, "%s", msg)` does.
///
/// The message is cut to `JMSG_LENGTH_MAX - 1` bytes and always terminated.
/// The cut falls on a UTF-8 character boundary, so the string stays valid
/// UTF-8; upstream cuts at the byte. An interior NUL becomes `?`, so the
/// message is not cut short there.
///
/// # Safety
///
/// `buffer` must be valid for writes of `JMSG_LENGTH_MAX` bytes, and no
/// reference to any of those bytes may be live: they are written through
/// `buffer` itself, so a pointer derived from it earlier stays usable.
pub(crate) unsafe fn write_message(buffer: *mut u8, msg: &str) {
    let mut length: usize = msg.len().min(JMSG_LENGTH_MAX - 1);
    while !msg.is_char_boundary(length) {
        length -= 1;
    }
    for (index, &byte) in msg.as_bytes()[..length].iter().enumerate() {
        let byte: u8 = if byte == 0 { b'?' } else { byte };
        // SAFETY: `index < length < JMSG_LENGTH_MAX`, so the write is inside
        // the array the caller vouched for.
        unsafe { buffer.add(index).write(byte) };
    }
    // SAFETY: `length <= JMSG_LENGTH_MAX - 1`; as above.
    unsafe { buffer.add(length).write(0) };
}

/// A TurboJPEG instance's error string: upstream's
/// `char errStr[JMSG_LENGTH_MAX]` inside `tjinstance` (`turbojpeg.c:109`).
///
/// `tj3GetErrorStr(handle)` returns [`InstanceErrorStr::as_ptr`] while the
/// handle has a current error. That address is the same for the handle's
/// whole life, and it stays readable until `tj3Destroy`: a later message
/// rewrites the bytes in place, as upstream's `SNPRINTF(this->errStr, ...)`
/// does, and nothing else writes them.
///
/// The array is its own heap block, owned through a raw pointer, not an array
/// inside `TjInstance`. Every entry point rebuilds a `&mut TjInstance` from
/// the handle, and that reference covers every byte of the instance, an
/// `UnsafeCell` field's included. A pointer into an inline array, handed out
/// before such a call, is not usable after it under Stacked Borrows (Miri's
/// default model; Tree Borrows accepts it), and the aliasing rules are not
/// settled enough to rely on the difference. The `&mut TjInstance` covers
/// only this struct's pointer field, not the block it points to. The crate
/// writes the block only through that pointer, and forms a shared reference to
/// it only in [`message`], whose borrow of `self` rules out a write while it
/// lives.
///
/// The raw pointer makes this type, and so `TjInstance`, neither `Send` nor
/// `Sync`. Nothing needs either: a handle crosses threads only as the C
/// caller's `*mut c_void`, under the rules `tj3GetErrorStr` states.
///
/// [`message`]: InstanceErrorStr::message
pub(crate) struct InstanceErrorStr {
    buffer: NonNull<[u8; JMSG_LENGTH_MAX]>,
}

impl InstanceErrorStr {
    /// A string that reads "No error".
    pub(crate) fn new() -> Self {
        let block: Box<[u8; JMSG_LENGTH_MAX]> = Box::new(no_error_array());
        Self {
            buffer: NonNull::from(Box::leak(block)),
        }
    }

    /// Record `msg`, cut and terminated as [`write_message`] does.
    pub(crate) fn set(&mut self, msg: &str) {
        // SAFETY: `self.buffer` is the `JMSG_LENGTH_MAX`-byte block this value
        // owns until `drop`. `&mut self` rules out a live `message` borrow, and
        // the crate forms no other reference to the block. A C caller holding
        // the address from `as_ptr` must not read it while the owning thread
        // is inside a call on the handle; `tj3GetErrorStr` states that, as
        // upstream's `errStr` has the same rule.
        unsafe { write_message(self.buffer.as_ptr().cast::<u8>(), msg) };
    }

    /// The array's address, the same for this value's whole life.
    pub(crate) fn as_ptr(&self) -> *const c_char {
        self.buffer.as_ptr().cast::<c_char>().cast_const()
    }

    /// The current message.
    pub(crate) fn message(&self) -> &CStr {
        // SAFETY: the block lives as long as `self`, and always holds a
        // terminator: `new` starts it as `no_error_array()`, and
        // `write_message` writes one at or before index 199. Writing needs
        // `&mut self`, so nothing writes while the returned borrow lives.
        unsafe { CStr::from_ptr(self.as_ptr()) }
    }
}

impl Drop for InstanceErrorStr {
    fn drop(&mut self) {
        // SAFETY: `self.buffer` came from `Box::leak` in `new`, and only this
        // `drop` frees it, once.
        drop(unsafe { Box::from_raw(self.buffer.as_ptr()) });
    }
}

#[cfg(test)]
mod tests {
    use super::{InstanceErrorStr, JMSG_LENGTH_MAX};

    /// A message that does not fit is cut on a character boundary, as the
    /// per-thread string's is. "é" is two bytes, so 150 of them (300 bytes)
    /// put byte 199 in the middle of the hundredth; the cut keeps 99 whole
    /// characters.
    #[test]
    fn long_message_is_cut_on_a_character_boundary() {
        let mut error_str: InstanceErrorStr = InstanceErrorStr::new();
        error_str.set(&"é".repeat(150));
        let stored: &str = error_str.message().to_str().expect("UTF-8");
        assert_eq!(stored, "é".repeat(99));
        assert!(stored.len() < JMSG_LENGTH_MAX);
    }

    /// An interior NUL does not end the message early.
    #[test]
    fn interior_nul_is_replaced() {
        let mut error_str: InstanceErrorStr = InstanceErrorStr::new();
        error_str.set("bad\0byte");
        assert_eq!(error_str.message().to_str(), Ok("bad?byte"));
    }

    /// A new value reads upstream's initial "No error", and a later message is
    /// written at the same address.
    #[test]
    fn set_rewrites_in_place() {
        let mut error_str: InstanceErrorStr = InstanceErrorStr::new();
        assert_eq!(error_str.message().to_str(), Ok("No error"));
        let address: *const std::ffi::c_char = error_str.as_ptr();
        error_str.set("tj3Compress8(): something failed");
        assert_eq!(
            error_str.message().to_str(),
            Ok("tj3Compress8(): something failed")
        );
        assert_eq!(error_str.as_ptr(), address);
    }
}

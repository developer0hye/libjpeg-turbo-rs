//! TJ3 buffer-sizing and scaling-factor helpers.
//!
//! These are pure computations (no handle required) that complete the TJ3
//! C API surface needed by `tjunittest`:
//!
//! ```c
//! size_t tj3JPEGBufSize(int width, int height, int jpegSubsamp);
//! size_t tj3YUVBufSize(int width, int align, int height, int subsamp);
//! size_t tj3YUVPlaneSize(int componentID, int width, int stride,
//!                        int height, int subsamp);
//! int    tj3YUVPlaneWidth(int componentID, int width, int subsamp);
//! int    tj3YUVPlaneHeight(int componentID, int height, int subsamp);
//! tjscalingfactor *tj3GetScalingFactors(int *numScalingFactors);
//! ```
//!
//! The functions return 0 / -1 on invalid input and record the message in
//! the calling thread's no-handle error string, which `tj3GetErrorStr(NULL)`
//! returns, as upstream's `THROWG` does.

use std::cell::UnsafeCell;
use std::ffi::{c_char, c_int, c_void};

use libjpeg_turbo_rs::tj3::TjHandle;

use crate::header::TjScalingFactor;

/// TJ subsampling index → (MCU width in pixels, MCU height in pixels).
/// Values match the `tjMCUWidth`/`tjMCUHeight` tables in
/// `references/libjpeg-turbo/src/turbojpeg.h`.
const TJ_MCU_WIDTH: [i32; 9] = [8, 16, 16, 8, 8, 32, 8, 32, 16];
const TJ_MCU_HEIGHT: [i32; 9] = [8, 8, 16, 8, 16, 8, 32, 16, 32];

/// Accept any subsampling index in `0..TJ_NUMSAMP` (9) and report
/// whether it is the special gray-only mode.
fn mcu_for_tj(tjsamp: c_int) -> Option<(usize, usize)> {
    if !(0..TJ_MCU_WIDTH.len() as c_int).contains(&tjsamp) {
        return None;
    }
    Some((
        TJ_MCU_WIDTH[tjsamp as usize] as usize,
        TJ_MCU_HEIGHT[tjsamp as usize] as usize,
    ))
}

/// Is the subsampling `TJSAMP_GRAY`? Gray images only have a Y plane, so
/// the chrominance plane sizes are 0.
///
/// Shared with `yuv.rs` rather than restated there: this module sizes the
/// buffer and the YUV workers fill it, so the two disagreeing about how many
/// planes a GRAY image has is precisely the P4-165 defect — the workers read
/// and wrote three planes' worth of a buffer sized here at one.
pub(crate) fn is_gray(tjsamp: c_int) -> bool {
    tjsamp == 3
}

/// `TJ_NUMSAMP` — the upper bound of valid TJSAMP_* indices.
const TJ_NUMSAMP: c_int = 9;

fn pad_up(value: usize, alignment: usize) -> usize {
    if alignment == 0 {
        return value;
    }
    // Align up to `alignment` (which need not be a power of two for
    // the 32×16 / 16×32 MCUs).
    value.div_ceil(alignment) * alignment
}

// ---------------------------------------------------------------------------
// Per-thread error string for no-handle calls (P4-301, #734).
// ---------------------------------------------------------------------------

/// `JMSG_LENGTH_MAX` (`jpeglib.h:792`): the size of upstream's `errStr`.
const NO_HANDLE_ERROR_CAPACITY: usize = 200;

/// Upstream's initial `errStr`, which a thread that has not failed reads.
const NO_ERROR: &[u8] = b"No error";

const fn initial_no_handle_error() -> [u8; NO_HANDLE_ERROR_CAPACITY] {
    let mut buffer: [u8; NO_HANDLE_ERROR_CAPACITY] = [0; NO_HANDLE_ERROR_CAPACITY];
    let mut index: usize = 0;
    while index < NO_ERROR.len() {
        buffer[index] = NO_ERROR[index];
        index += 1;
    }
    buffer
}

std::thread_local! {
    /// Upstream's `static THREAD_LOCAL char errStr[JMSG_LENGTH_MAX] =
    /// "No error"` (`turbojpeg.c:63`).
    ///
    /// `tj3GetErrorStr(NULL)` returns this array's address, so it has to
    /// stay put. A per-thread array lives at one address until its thread
    /// exits, and an error only rewrites its bytes, so a pointer the caller
    /// holds never dangles while the thread runs. Each thread sees only its
    /// own errors. The old store, one process-global `Mutex<Option<CString>>`,
    /// freed the string a returned pointer pointed into at the next no-handle
    /// error on any thread, and showed one thread's error to another.
    ///
    /// No `Drop` and a `const` initializer: on targets with native thread
    /// locals (every target this crate ships for), the slot has no
    /// destructor, so `with` never fails during thread teardown. It is
    /// written only through the raw pointer `UnsafeCell::get` returns. A
    /// `&mut` to the array would claim it exclusively and could invalidate
    /// the pointer a caller holds.
    static NO_HANDLE_ERROR: UnsafeCell<[u8; NO_HANDLE_ERROR_CAPACITY]> =
        const { UnsafeCell::new(initial_no_handle_error()) };
}

/// Record `msg` as the calling thread's no-handle error.
///
/// Like upstream's `SNPRINTF(errStr, JMSG_LENGTH_MAX, ...)`, the message is cut
/// to `JMSG_LENGTH_MAX - 1` bytes and always terminated. The cut falls on a
/// UTF-8 character boundary, so the string stays valid UTF-8; upstream cuts at
/// the byte. An interior NUL becomes `?`, so the message is not cut short
/// there.
pub(crate) fn set_no_handle_error(msg: &str) {
    let mut length: usize = msg.len().min(NO_HANDLE_ERROR_CAPACITY - 1);
    while !msg.is_char_boundary(length) {
        length -= 1;
    }
    NO_HANDLE_ERROR.with(|cell: &UnsafeCell<[u8; NO_HANDLE_ERROR_CAPACITY]>| {
        let buffer: *mut u8 = cell.get().cast::<u8>();
        for (index, &byte) in msg.as_bytes()[..length].iter().enumerate() {
            let byte: u8 = if byte == 0 { b'?' } else { byte };
            // SAFETY: `index < length < NO_HANDLE_ERROR_CAPACITY`, so the write
            // is inside this thread's array. The crate never forms a `&mut` to
            // the array, and no shared reference to its bytes outlives the call
            // that formed it: this function writes through the raw pointer, and
            // `no_handle_error_ptr` hands out a raw pointer. A caller on this
            // thread is inside this call, so it is not reading. A caller that
            // passed the pointer to another thread must not read it there while
            // this thread records an error; that is the caller's obligation,
            // stated on `tj3GetErrorStr`, as it is upstream's.
            unsafe { buffer.add(index).write(byte) };
        }
        // SAFETY: `length <= NO_HANDLE_ERROR_CAPACITY - 1`; as above.
        unsafe { buffer.add(length).write(0) };
    });
}

/// The calling thread's no-handle error string: a NUL-terminated string that
/// reads "No error" until a no-handle call on this thread fails.
///
/// The address is the same on every call from one thread, and it is valid
/// until that thread exits, as upstream's `errStr` is. A later error on the
/// same thread changes what it reads.
pub(crate) fn no_handle_error_ptr() -> *const c_char {
    NO_HANDLE_ERROR.with(|cell: &UnsafeCell<[u8; NO_HANDLE_ERROR_CAPACITY]>| {
        cell.get().cast::<c_char>().cast_const()
    })
}

// ---------------------------------------------------------------------------
// tj3JPEGBufSize
// ---------------------------------------------------------------------------

/// `tj3JPEGBufSize(width, height, jpegSubsamp) -> size_t`.
///
/// Implements libjpeg-turbo's canonical formula:
///
/// ```text
/// chromasf = subsamp == GRAY ? 0 : 4 * 64 / (mcuw * mcuh)
/// retval   = PAD(width, mcuw) * PAD(height, mcuh) * (2 + chromasf) + 2048
/// ```
///
/// Overflow is checked against `usize::MAX`; on a 64-bit host the
/// overflow gate only trips for truly enormous images (26755×26755×6 at
/// 4:4:4 fits, so the test's overflow check passes through the
/// sufficient-size branch).
#[no_mangle]
pub extern "C" fn tj3JPEGBufSize(width: c_int, height: c_int, jpeg_subsamp: c_int) -> usize {
    crate::unwind_guard!(0, {
        if width < 1 || height < 1 || !(-1..TJ_NUMSAMP).contains(&jpeg_subsamp) {
            set_no_handle_error("tj3JPEGBufSize: invalid argument");
            return 0;
        }

        // TJSAMP_UNKNOWN (-1) is treated as TJSAMP_444 for sizing, per the
        // turbojpeg.h contract: "a buffer large enough for no-subsampling is
        // also large enough for anything else".
        let effective_subsamp: c_int = if jpeg_subsamp == -1 { 0 } else { jpeg_subsamp };
        let Some((mcuw, mcuh)): Option<(usize, usize)> = mcu_for_tj(effective_subsamp) else {
            set_no_handle_error("tj3JPEGBufSize: invalid subsampling");
            return 0;
        };

        // GRAY has no chroma; every other subsampling counts 4 chroma samples per
        // `mcuw * mcuh` MCU (matching `4 * 64 / (mcuw * mcuh)` where samples are
        // 8×8 blocks).
        let chromasf: usize = if is_gray(effective_subsamp) {
            0
        } else {
            (4 * 64) / (mcuw * mcuh)
        };

        let padded_w: usize = pad_up(width as usize, mcuw);
        let padded_h: usize = pad_up(height as usize, mcuh);

        padded_w
            .checked_mul(padded_h)
            .and_then(|v| v.checked_mul(2 + chromasf))
            .and_then(|v| v.checked_add(2048))
            .unwrap_or_else(|| {
                set_no_handle_error("tj3JPEGBufSize: image is too large");
                0
            })
    })
}

// ---------------------------------------------------------------------------
// tj3YUVBufSize
// ---------------------------------------------------------------------------

/// `tj3YUVBufSize(width, align, height, subsamp) -> size_t`.
///
/// `align` must be a strictly positive power of two. When `align > 1`
/// each plane row stride is rounded up to a multiple of `align` per the
/// libjpeg-turbo spec.
#[no_mangle]
pub extern "C" fn tj3YUVBufSize(
    width: c_int,
    align: c_int,
    height: c_int,
    subsamp: c_int,
) -> usize {
    crate::unwind_guard!(0, {
        if width < 1 || height < 1 {
            set_no_handle_error("tj3YUVBufSize: width/height must be > 0");
            return 0;
        }
        if align < 1 || (align as u32).count_ones() != 1 {
            set_no_handle_error("tj3YUVBufSize: align must be a power of 2");
            return 0;
        }
        if !(0..TJ_NUMSAMP).contains(&subsamp) {
            set_no_handle_error("tj3YUVBufSize: invalid subsampling");
            return 0;
        }

        let n_planes: usize = if is_gray(subsamp) { 1 } else { 3 };
        let mut total: usize = 0;
        for c in 0..n_planes {
            let pw: usize = plane_width(c as c_int, width, subsamp);
            let ph: usize = plane_height(c as c_int, height, subsamp);
            if pw == 0 || ph == 0 {
                set_no_handle_error("tj3YUVBufSize: zero plane dimension");
                return 0;
            }
            let stride: usize = pad_up(pw, align as usize);
            let plane: Option<usize> = stride.checked_mul(ph);
            let plane: usize = match plane {
                Some(v) => v,
                None => {
                    set_no_handle_error("tj3YUVBufSize: image is too large");
                    return 0;
                }
            };
            total = match total.checked_add(plane) {
                Some(v) => v,
                None => {
                    set_no_handle_error("tj3YUVBufSize: image is too large");
                    return 0;
                }
            };
        }
        total
    })
}

/// Internal plane-width helper (shared by tj3YUVBufSize / tj3YUVPlaneSize /
/// tj3YUVPlaneWidth to keep the C formula in one place).
fn plane_width(component: c_int, width: c_int, subsamp: c_int) -> usize {
    if width < 1 {
        return 0;
    }
    let Some((mcuw, _)): Option<(usize, usize)> = mcu_for_tj(subsamp) else {
        return 0;
    };
    let ph: usize = mcuw / 8; // luma blocks along width
                              // C pads the *width* to a multiple of the horizontal subsampling ratio —
                              // `PAD(width, tjMCUWidth[subsamp] / 8)` (turbojpeg.c:1130) — not to the MCU
                              // width in pixels. The padding exists only so the chroma division below is
                              // exact; padding by 8x more than C over-sized every plane whose width was
                              // not already MCU-aligned (P4-128).
    let padded: usize = pad_up(width as usize, ph);
    if component == 0 {
        padded
    } else if is_gray(subsamp) {
        0
    } else {
        // Chroma horizontal subsampling divides the luma width by ph.
        padded / ph
    }
}

fn plane_height(component: c_int, height: c_int, subsamp: c_int) -> usize {
    if height < 1 {
        return 0;
    }
    let Some((_, mcuh)): Option<(usize, usize)> = mcu_for_tj(subsamp) else {
        return 0;
    };
    let pv: usize = mcuh / 8; // luma blocks along height
                              // `PAD(height, tjMCUHeight[subsamp] / 8)` (turbojpeg.c:1164) — same
                              // reasoning as `plane_width`.
    let padded: usize = pad_up(height as usize, pv);
    if component == 0 {
        padded
    } else if is_gray(subsamp) {
        0
    } else {
        padded / pv
    }
}

// ---------------------------------------------------------------------------
// tj3YUVPlaneSize
// ---------------------------------------------------------------------------

/// `tj3YUVPlaneSize(componentID, width, stride, height, subsamp) -> size_t`.
#[no_mangle]
pub extern "C" fn tj3YUVPlaneSize(
    component_id: c_int,
    width: c_int,
    stride: c_int,
    height: c_int,
    subsamp: c_int,
) -> usize {
    crate::unwind_guard!(0, {
        if !(0..=2).contains(&component_id) {
            set_no_handle_error("tj3YUVPlaneSize: componentID out of range");
            return 0;
        }
        if width < 1 || height < 1 {
            set_no_handle_error("tj3YUVPlaneSize: width/height must be > 0");
            return 0;
        }
        if !(0..TJ_NUMSAMP).contains(&subsamp) {
            set_no_handle_error("tj3YUVPlaneSize: invalid subsampling");
            return 0;
        }

        // Gray: only the Y plane is valid; Cb/Cr return 0 (no error).
        if is_gray(subsamp) && component_id != 0 {
            return 0;
        }

        let pw: usize = plane_width(component_id, width, subsamp);
        let ph: usize = plane_height(component_id, height, subsamp);
        if pw == 0 || ph == 0 {
            set_no_handle_error("tj3YUVPlaneSize: zero plane dimension");
            return 0;
        }

        // Use `stride = pw` when the caller passes 0.
        let effective_stride: usize = if stride == 0 {
            pw
        } else if stride < 0 {
            set_no_handle_error("tj3YUVPlaneSize: stride must be >= 0");
            return 0;
        } else {
            stride as usize
        };
        if effective_stride < pw {
            set_no_handle_error("tj3YUVPlaneSize: stride smaller than plane width");
            return 0;
        }

        effective_stride
            .checked_mul(ph - 1)
            .and_then(|v| v.checked_add(pw))
            .unwrap_or_else(|| {
                set_no_handle_error("tj3YUVPlaneSize: image is too large");
                0
            })
    })
}

// ---------------------------------------------------------------------------
// tj3YUVPlaneWidth / tj3YUVPlaneHeight
// ---------------------------------------------------------------------------

/// `tj3YUVPlaneWidth(componentID, width, subsamp) -> int`.
/// Returns 0 on invalid input, matching C behavior documented in
/// `turbojpeg.h`. `tjunittest`'s `overflowTest` exercises `width = INT_MAX`,
/// which pads up past `INT_MAX` and must therefore produce an overflow
/// error.
#[no_mangle]
pub extern "C" fn tj3YUVPlaneWidth(component_id: c_int, width: c_int, subsamp: c_int) -> c_int {
    crate::unwind_guard!(0, {
        if !(0..=2).contains(&component_id) {
            set_no_handle_error("tj3YUVPlaneWidth: componentID out of range");
            return 0;
        }
        if width < 1 {
            set_no_handle_error("tj3YUVPlaneWidth: width must be > 0");
            return 0;
        }
        if !(0..TJ_NUMSAMP).contains(&subsamp) {
            set_no_handle_error("tj3YUVPlaneWidth: invalid subsampling");
            return 0;
        }
        // Upstream folds this into the same `componentID >= nc` test as the
        // out-of-range case, so it raises `THROWG("Invalid argument", 0)` and
        // fills the no-handle error slot (turbojpeg.c:1126-1128). Returning a
        // bare 0 left `tj3GetErrorStr(NULL)` reporting whatever came before.
        if is_gray(subsamp) && component_id != 0 {
            set_no_handle_error("tj3YUVPlaneWidth: componentID out of range");
            return 0;
        }
        let pw: usize = plane_width(component_id, width, subsamp);
        if pw == 0 || pw > c_int::MAX as usize {
            set_no_handle_error("tj3YUVPlaneWidth: plane width overflows int");
            return 0;
        }
        pw as c_int
    })
}

/// `tj3YUVPlaneHeight(componentID, height, subsamp) -> int`.
#[no_mangle]
pub extern "C" fn tj3YUVPlaneHeight(component_id: c_int, height: c_int, subsamp: c_int) -> c_int {
    crate::unwind_guard!(0, {
        if !(0..=2).contains(&component_id) {
            set_no_handle_error("tj3YUVPlaneHeight: componentID out of range");
            return 0;
        }
        if height < 1 {
            set_no_handle_error("tj3YUVPlaneHeight: height must be > 0");
            return 0;
        }
        if !(0..TJ_NUMSAMP).contains(&subsamp) {
            set_no_handle_error("tj3YUVPlaneHeight: invalid subsampling");
            return 0;
        }
        // See `tj3YUVPlaneWidth`: upstream reports this through the same
        // `componentID >= nc` throw, error slot included.
        if is_gray(subsamp) && component_id != 0 {
            set_no_handle_error("tj3YUVPlaneHeight: componentID out of range");
            return 0;
        }
        let ph: usize = plane_height(component_id, height, subsamp);
        if ph == 0 || ph > c_int::MAX as usize {
            set_no_handle_error("tj3YUVPlaneHeight: plane height overflows int");
            return 0;
        }
        ph as c_int
    })
}

// ---------------------------------------------------------------------------
// tj3GetScalingFactors
// ---------------------------------------------------------------------------

/// Static, per-process table of scaling factors — we hand a raw pointer to
/// C callers with the documented lifetime "valid for the duration of the
/// process". Using a `OnceLock`-wrapped `Vec` keeps us on safe Rust while
/// preserving the C contract.
fn scaling_factor_table() -> &'static [TjScalingFactor] {
    use std::sync::OnceLock;
    static TABLE: OnceLock<Vec<TjScalingFactor>> = OnceLock::new();
    TABLE.get_or_init(|| {
        TjHandle::scaling_factors()
            .into_iter()
            .map(|(num, denom)| TjScalingFactor {
                num: num as c_int,
                denom: denom as c_int,
            })
            .collect()
    })
}

/// `tj3GetScalingFactors(numScalingFactors) -> tjscalingfactor *`.
///
/// Returns a pointer to a statically-owned array of `tjscalingfactor`s.
/// The caller MUST NOT free the pointer. `numScalingFactors` is written
/// with the count.
///
/// # Safety
///
/// C ABI entry point. `num_scaling_factors` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3GetScalingFactors(
    num_scaling_factors: *mut c_int,
) -> *mut TjScalingFactor {
    crate::unwind_guard!(std::ptr::null_mut(), {
        let table: &[TjScalingFactor] = scaling_factor_table();
        if !num_scaling_factors.is_null() {
            // SAFETY: caller-provided; NULL was rejected above.
            unsafe {
                *num_scaling_factors = table.len() as c_int;
            }
        }
        // Casting away const is sound because the table never mutates; the C
        // ABI uses a mutable pointer for historical reasons only.
        table.as_ptr() as *mut TjScalingFactor
    })
}

// Silence unused c_void import (used transitively by submodules when
// glob-imported in lib.rs).
#[allow(dead_code)]
const _VOID_MARKER: *const c_void = std::ptr::null();

#[cfg(test)]
mod no_handle_error_tests {
    use super::{no_handle_error_ptr, set_no_handle_error, NO_HANDLE_ERROR_CAPACITY};
    use std::ffi::CStr;

    /// The calling thread's no-handle error, copied out.
    fn current() -> String {
        // SAFETY: `no_handle_error_ptr` returns this thread's NUL-terminated
        // buffer, and nothing writes it while this copy runs.
        unsafe { CStr::from_ptr(no_handle_error_ptr()) }
            .to_str()
            .expect("the stored message is UTF-8")
            .to_owned()
    }

    /// P4-301 (#734): a message cut to the buffer ends on a character
    /// boundary. "é" is two bytes, so 150 of them (300 bytes) put byte 199 in
    /// the middle of the hundredth; the cut keeps 99 whole characters.
    #[test]
    fn long_message_is_cut_on_a_character_boundary() {
        let message: String = "é".repeat(150);
        set_no_handle_error(&message);
        let stored: String = current();
        assert_eq!(stored.len(), 198);
        assert_eq!(stored, "é".repeat(99));
    }

    /// P4-301 (#734): an interior NUL would end the C string early, so it is
    /// stored as `?`, and the rest of the message survives. The old global
    /// slot did the same; this pins that the new buffer kept it.
    #[test]
    fn interior_nul_is_replaced_rather_than_ending_the_message() {
        set_no_handle_error("before\0after");
        assert_eq!(current(), "before?after");
    }

    /// P4-301 (#734): a message of exactly `JMSG_LENGTH_MAX - 1` bytes fits
    /// whole, and one byte more loses its last byte.
    #[test]
    fn message_at_the_capacity_boundary() {
        let fits: String = "a".repeat(NO_HANDLE_ERROR_CAPACITY - 1);
        set_no_handle_error(&fits);
        assert_eq!(current(), fits);

        let too_long: String = "b".repeat(NO_HANDLE_ERROR_CAPACITY);
        set_no_handle_error(&too_long);
        assert_eq!(current(), "b".repeat(NO_HANDLE_ERROR_CAPACITY - 1));
    }

    /// P4-301 (#734): a shorter message written over a longer one ends at its
    /// own terminator, so no byte of the longer one is read after it.
    #[test]
    fn shorter_message_after_a_longer_one_is_terminated() {
        set_no_handle_error(&"x".repeat(NO_HANDLE_ERROR_CAPACITY + 50));
        set_no_handle_error("short");
        assert_eq!(current(), "short");
    }
}

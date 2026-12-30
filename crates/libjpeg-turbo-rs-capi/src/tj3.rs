//! TurboJPEG 3 handle lifecycle + get/set + error reporting.
//!
//! This module provides the canonical `tj3*` `extern "C"` surface used by
//! downstream C consumers. The handle is an opaque `*mut c_void`; the real
//! allocation is a `Box<TjInstance>` that owns the inner Rust `TjHandle`
//! plus a buffered error message so `tj3GetErrorStr` can return a stable
//! `const char *`.
//!
//! Constant values match libjpeg-turbo's `turbojpeg.h`:
//! - `TJINIT_COMPRESS = 0`, `TJINIT_DECOMPRESS = 1`, `TJINIT_TRANSFORM = 2`
//!   — a plain C enum (`turbojpeg.h:91-105`), not bit flags. This line read
//!   `1, 2, 4` until 2026-08-12, contradicting `tj3Init`'s own doc comment
//!   twelve lines below and the `0..TJ_NUMINIT` range the code accepts.
//! - `TJPARAM_*` numeric IDs follow the C header order.

use std::ffi::{c_char, c_int, c_void, CStr};

use libjpeg_turbo_rs::tj3::{TjHandle, TjParam};

use crate::error_str::InstanceErrorStr;

/// What [`TjInstance::current_error`] reads while the handle has no current
/// error. `tj3GetErrorStr` returns a writable copy instead; see
/// [`crate::error_str::no_current_error_ptr`].
static NO_ERROR_C: &CStr = c"No error";

/// Internal allocation for a TJ3 handle.
///
/// Wraps the Rust-side `TjHandle`, the requested `initType`, and the last
/// error message. The message lives in a fixed array, as upstream's
/// `this->errStr` (`turbojpeg.c:109`), so the pointer `tj3GetErrorStr`
/// returns for it keeps its address until `tj3Destroy`; see
/// [`InstanceErrorStr`].
pub(crate) struct TjInstance {
    pub(crate) inner: TjHandle,
    // Recorded for future use by transform/compress/decompress selection.
    #[allow(dead_code)]
    pub(crate) init_type: c_int,
    last_error: InstanceErrorStr,
    last_error_code: c_int,
    /// Whether `last_error` holds the current error, upstream's
    /// `isInstanceError` (`turbojpeg.c:110`). [`TjInstance::clear_error`]
    /// clears it and leaves the text alone, as upstream's `GET_INSTANCE`
    /// family does (`:300-345`): a pointer to the text taken before a later
    /// successful call still reads it, which stock `tjbench`'s `THROW_TJ`
    /// relies on (`tjbench.c:65-85`).
    is_instance_error: bool,
    /// Upstream registers marker processors on the handle's shared dinfo the
    /// first time a transform batch saves markers (`jcopy_markers_setup`,
    /// `turbojpeg.c:2991-2994`), and there is no unregister API — the
    /// registration outlives `jpeg_abort_decompress` for the handle's whole
    /// life. The legacy NOREALLOC bridge consults this to tell a *cold*
    /// handle (the capacity pre-read starves marker saving — the P4-156
    /// ordering quirk) from a *warm* one, where the pre-read finds processors
    /// already registered and markers survive. Set whenever a batch would
    /// have registered processors upstream; never cleared (P4-156, #544).
    pub(crate) transform_markers_registered: bool,
    /// The buffer of this handle's last output, for the calls that bring it
    /// again (P4-366).
    pub(crate) last_output: crate::alloc::LastOutput,
}

impl TjInstance {
    pub(crate) fn new(init_type: c_int) -> Self {
        Self {
            inner: TjHandle::new(),
            init_type,
            last_error: InstanceErrorStr::new(),
            last_error_code: 0,
            is_instance_error: false,
            transform_markers_registered: false,
            last_output: crate::alloc::LastOutput::default(),
        }
    }

    /// Stash an error message + code, to be retrieved via `tj3GetErrorStr` /
    /// `tj3GetErrorCode`. Like upstream's `SNPRINTF(this->errStr,
    /// JMSG_LENGTH_MAX, ...)`, the message is cut to 199 bytes.
    pub(crate) fn set_error(&mut self, msg: impl AsRef<str>, code: c_int) {
        self.last_error.set(msg.as_ref());
        self.is_instance_error = true;
        self.last_error_code = code;
    }

    /// Record that the handle has no current error. The text stays in
    /// `last_error`, unchanged, as upstream never rewrites `this->errStr` on
    /// success; `tj3GetErrorStr` reads "No error" until the next error.
    /// `tj3Get` and the image I/O functions do not call it (P4-330).
    pub(crate) fn clear_error(&mut self) {
        self.is_instance_error = false;
        self.last_error_code = 0;
    }

    /// The handle's current error message, or "No error" when it has none:
    /// what `tj3GetErrorStr(handle)` reads.
    pub(crate) fn current_error(&self) -> &CStr {
        if self.is_instance_error {
            self.last_error.message()
        } else {
            NO_ERROR_C
        }
    }

    /// True if `TJPARAM_BOTTOMUP` is set on this handle. Used by the
    /// image-I/O wrappers (`tj3LoadImage8` / `tj3SaveImage8`) to
    /// flip row order on load/save.
    pub(crate) fn bottom_up_flag(&self) -> bool {
        self.inner.get(TjParam::BottomUp) != 0
    }
}

/// Upstream's "must be specified" gates, entry-point side (P4-155, #539).
///
/// A fresh handle carries `TJPARAM_QUALITY = -1` and `TJPARAM_SUBSAMP =
/// TJSAMP_UNKNOWN`; the lossy compress entries refuse until the caller
/// supplies both (`turbojpeg-mp.c:95-98` — skipped entirely when
/// `TJPARAM_LOSSLESS` is set), the YUV compress entries refuse
/// unconditionally (`turbojpeg.c:1350-1353` — YUV compress is inherently
/// lossy), and the YUV encode/decode entries need only the subsampling
/// (`turbojpeg.c:1597-1598`, `:2589-2590`). Runs after argument validation,
/// which is upstream's order. Returns `false` with the error stashed.
pub(crate) fn require_specified(
    inst: &mut TjInstance,
    function: &str,
    need_quality: bool,
    need_subsamp: bool,
) -> bool {
    use libjpeg_turbo_rs::tj3::TjParam;
    if need_quality && inst.inner.get(TjParam::Quality) == -1 {
        inst.set_error(
            format!("{function}: TJPARAM_QUALITY must be specified"),
            TJERR_FATAL,
        );
        return false;
    }
    if need_subsamp && inst.inner.get(TjParam::Subsampling) == -1 {
        inst.set_error(
            format!("{function}: TJPARAM_SUBSAMP must be specified"),
            TJERR_FATAL,
        );
        return false;
    }
    true
}

/// The lossy-compress shape of [`require_specified`]: a lossless compress
/// consults neither parameter.
pub(crate) fn require_lossy_compress_params(inst: &mut TjInstance, function: &str) -> bool {
    use libjpeg_turbo_rs::tj3::TjParam;
    if inst.inner.get(TjParam::Lossless) != 0 {
        return true;
    }
    require_specified(inst, function, true, true)
}

// TJ_NUMERR matches libjpeg-turbo: 0 = warning (non-fatal), 1 = fatal.
// `TJERR_WARNING = 0` marks a non-fatal result; `tj3GetICCProfile` records it
// when the image has no ICC profile.
pub(crate) const TJERR_WARNING: c_int = 0;
pub(crate) const TJERR_FATAL: c_int = 1;

/// Map a numeric `TJPARAM_*` constant to the internal `TjParam` enum.
fn param_from_c(param: c_int) -> Option<TjParam> {
    // Numeric layout matches turbojpeg.h TJPARAM_* enumeration.
    Some(match param {
        0 => TjParam::StopOnWarning,
        1 => TjParam::BottomUp,
        2 => TjParam::NoRealloc,
        3 => TjParam::Quality,
        4 => TjParam::Subsampling,
        5 => TjParam::Width,
        6 => TjParam::Height,
        7 => TjParam::Precision,
        8 => TjParam::ColorSpace,
        9 => TjParam::FastUpSample,
        10 => TjParam::FastDct,
        11 => TjParam::Optimize,
        12 => TjParam::Progressive,
        13 => TjParam::ScanLimit,
        14 => TjParam::Arithmetic,
        15 => TjParam::Lossless,
        16 => TjParam::LosslessPsv,
        17 => TjParam::LosslessPt,
        18 => TjParam::RestartBlocks,
        19 => TjParam::RestartRows,
        20 => TjParam::XDensity,
        21 => TjParam::YDensity,
        22 => TjParam::DensityUnits,
        23 => TjParam::MaxMemory,
        24 => TjParam::MaxPixels,
        25 => TjParam::SaveMarkers,
        _ => return None,
    })
}

/// Read-only parameters: `tj3Set` must reject attempts to write them.
///
/// `TJPARAM_PRECISION` is writable for encode: callers use `tj3Set(h,
/// TJPARAM_PRECISION, value)` before calling `tj3Compress8/12/16` with
/// lossless mode to request a specific sample precision (e.g. 4-bit for
/// 8-bit-depth sources). After `tj3DecompressHeader` / `tj3Decompress` the
/// field reflects the precision stored in the JPEG stream (effectively
/// read-only until the next encode call), but the *param store* must accept
/// writes so encode callers can override it.
fn is_read_only(param: TjParam) -> bool {
    matches!(param, TjParam::Width | TjParam::Height)
}

/// Run `f` with a mutable borrow of the `TjInstance` behind `handle`, or
/// return `None` if the pointer is NULL.
///
/// # Why a closure rather than a returned reference
///
/// This replaces `handle_as_mut<'a>(*mut c_void) -> Option<&'a mut TjInstance>`
/// (P4-137, #476). That signature let the *caller* choose `'a`, so the borrow
/// checker never tied the reference to anything: two calls could produce two
/// live `&mut TjInstance` aliasing one instance, which is instant UB, with
/// nothing in the type system to flag it.
///
/// Here `'a` is chosen by `with_handle`, not by the caller. The borrow cannot
/// outlive the closure, so a second overlapping `&mut` to the same instance is
/// no longer constructible by ordinary code — the compiler rejects it. Nesting
/// two `with_handle` calls on the same pointer is still possible and still
/// wrong; that is the caller's obligation, recorded below.
///
/// # Safety
///
/// * `handle` must be NULL, or a pointer returned by [`tj3Init`] that has not
///   been passed to [`tj3Destroy`].
/// * It must be correctly aligned for `TjInstance` and point to a live
///   instance — guaranteed if it came from `tj3Init` unmodified.
/// * **Exclusivity:** no other `with_handle` call on the same handle may be
///   active, on this thread or any other, for the duration of `f`. Reentering
///   through a C callback with the same handle violates this just as surely as
///   a second thread does.
/// * `f` must not destroy the handle it is given.
///
/// Nothing here can check any of these — a raw pointer carries no provenance
/// the callee can inspect. Detecting stale or double use needs
/// generation-tagged handles in a registry, which P4-137 records as an open
/// decision (its criterion 6) rather than something this signature supplies.
pub(crate) unsafe fn with_handle<R>(
    handle: *mut c_void,
    f: impl FnOnce(&mut TjInstance) -> R,
) -> Option<R> {
    if handle.is_null() {
        return None;
    }
    // SAFETY: the caller guarantees `handle` is a live, aligned `TjInstance`
    // from `tj3Init` and that no other borrow of it is active. The reference
    // is confined to `f` — its lifetime is this block, not the caller's
    // choice — so it cannot escape or alias a later one.
    let inst: &mut TjInstance = unsafe { &mut *(handle as *mut TjInstance) };
    Some(f(inst))
}

// ---------------------------------------------------------------------------
// Extern "C" surface
// ---------------------------------------------------------------------------

/// `TURBOJPEG_VERSION_NUMBER` — mirror of the C macro in turbojpeg.h.
/// Kept here so `tj3InitVersion` can rubber-stamp requests that match
/// what the compiled-against header advertised.
pub(crate) const TURBOJPEG_VERSION_NUMBER: c_int = 3_002_000;

/// `tj3Init(initType)` — allocate a TurboJPEG 3 handle.
///
/// `initType` is an enum value defined by `enum TJINIT` in `turbojpeg.h`:
/// `TJINIT_COMPRESS = 0`, `TJINIT_DECOMPRESS = 1`, `TJINIT_TRANSFORM = 2`.
/// Anything outside `[0, TJ_NUMINIT = 3)` returns `NULL`.
///
/// In the C header, `tj3Init` is a macro that expands to
/// `tj3InitVersion(initType, TURBOJPEG_VERSION_NUMBER)`; we export both
/// symbols so callers compiled against either spelling resolve.
#[no_mangle]
pub extern "C" fn tj3Init(init_type: c_int) -> *mut c_void {
    crate::unwind_guard!(std::ptr::null_mut(), {
        tj3InitVersion(init_type, TURBOJPEG_VERSION_NUMBER)
    })
}

/// `tj3InitVersion(initType, apiVersion)` — the real init entry point.
///
/// We accept any `apiVersion` that is `>= 3_000_000` (TurboJPEG 3.0) so
/// future C tools can link against us without a rebuild. Older versions
/// would depend on the pre-TJ3 surface and are rejected.
#[no_mangle]
pub extern "C" fn tj3InitVersion(init_type: c_int, api_version: c_int) -> *mut c_void {
    crate::unwind_guard!(std::ptr::null_mut(), {
        // `initType` is an enum (0=COMPRESS, 1=DECOMPRESS, 2=TRANSFORM);
        // validation follows the C reference: reject < 0, >= TJ_NUMINIT (3).
        const TJ_NUMINIT: c_int = 3;
        if !(0..TJ_NUMINIT).contains(&init_type) {
            return std::ptr::null_mut();
        }
        // turbojpeg.c::tj3InitVersion accepts any apiVersion in [1_000_000,
        // 999_999_999]; match that so clients built against older headers
        // still resolve.
        if !(1_000_000..=999_999_999).contains(&api_version) {
            return std::ptr::null_mut();
        }
        let boxed: Box<TjInstance> = Box::new(TjInstance::new(init_type));
        Box::into_raw(boxed) as *mut c_void
    })
}

/// `tj3Destroy(handle)` — free a handle. NULL is a no-op.
///
/// # Safety
///
/// `handle` must be NULL, or a handle returned by [`tj3Init`] that has not
/// already been destroyed. Ownership transfers here: the allocation is
/// reclaimed through `Box::from_raw`, so the pointer dangles on return and
/// must not be used again.
///
/// **Calling this twice with the same handle is a double free**, and no check
/// here can catch it — the pointer looks identical both times. Detecting it
/// needs generation-tagged handles in a registry, which P4-137 records as an
/// open decision rather than something this signature can supply.
///
/// The caller must also ensure no other thread is inside a call using the same
/// handle: those reconstruct `&mut TjInstance` from it and would alias.
#[no_mangle]
pub unsafe extern "C" fn tj3Destroy(handle: *mut c_void) {
    crate::unwind_guard!((), {
        if handle.is_null() {
            return;
        }
        // SAFETY: `handle` came from `Box::into_raw(Box<TjInstance>)` above.
        unsafe {
            drop(Box::from_raw(handle as *mut TjInstance));
        }
    })
}

/// `tj3Set(handle, param, value)` — set a TJ3 parameter.
///
/// Returns 0 on success, -1 on error (invalid handle, unknown parameter,
/// read-only parameter, or value out of range).
///
/// # Safety
///
/// C ABI entry point. `handle` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3Set(handle: *mut c_void, param: c_int, value: c_int) -> c_int {
    crate::unwind_guard!(-1, {
        // Defined outside the `unsafe` block below so the body's own `unsafe`
        // blocks stay meaningful rather than nesting inside a blanket one.
        let body = |inst: &mut TjInstance| -> c_int {
            let p: TjParam = match param_from_c(param) {
                Some(p) => p,
                None => {
                    inst.set_error(format!("unknown TJPARAM id {param}"), TJERR_FATAL);
                    return -1;
                }
            };

            if is_read_only(p) {
                inst.set_error(format!("TJPARAM id {param} is read-only"), TJERR_FATAL);
                return -1;
            }

            match inst.inner.set(p, value) {
                Ok(()) => {
                    inst.clear_error();
                    0
                }
                Err(e) => {
                    inst.set_error(e.to_string(), TJERR_FATAL);
                    -1
                }
            }
        };

        // SAFETY: `with_handle` NULL-checks; the caller owns handle validity
        // and exclusivity per its contract.
        unsafe { with_handle(handle, body) }.unwrap_or(-1)
    })
}

/// `tj3Get(handle, param)` — read a TJ3 parameter.
///
/// Returns the parameter value, or -1 for a NULL handle or an unknown
/// `param`. Like upstream's (`turbojpeg.c:865-925`), it only reads: it records
/// no error and leaves the handle's error state as it was.
///
/// # Safety
///
/// C ABI entry point. `handle` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3Get(handle: *mut c_void, param: c_int) -> c_int {
    crate::unwind_guard!(-1, {
        let body = |inst: &mut TjInstance| -> c_int {
            match param_from_c(param) {
                // Upstream's `tj3Get` only reads (`turbojpeg.c:865`): it
                // leaves the error state, so `tjbench`'s `THROW_TJ` can query
                // `TJPARAM_STOPONWARNING` between taking the error and
                // printing it (`tjbench.c:65-85`). An unknown id returns -1
                // the same way (`:925`).
                Some(p) => inst.inner.get(p),
                None => -1,
            }
        };

        // SAFETY: as `tj3Set` above.
        unsafe { with_handle(handle, body) }.unwrap_or(-1)
    })
}

/// `tj3GetErrorStr(handle)` — return the last error message.
///
/// A NULL handle returns the calling thread's no-handle error string, which
/// `tj3JPEGBufSize`, `tj3YUVBufSize` and the other handle-less calls fill
/// when they fail, and which reads "No error" on a thread that has not
/// failed. As upstream's `errStr` (`turbojpeg.c:63`, `:678-687`), it is one
/// fixed array per thread, so the returned pointer stays valid until the
/// thread exits and reads the thread's latest no-handle error (P4-301, #734).
/// `tjunittest`'s `overflowTest()` calls `tj3GetErrorStr(NULL)` after a
/// sizing call (`tjunittest.c:763-776`).
///
/// The bytes behind that pointer change in place whenever the thread's
/// no-handle string is rewritten, and a failing handle-less call is not the
/// only writer: handle calls that size a buffer through `tj3JPEGBufSize`
/// (`tjCompress2` under `TJFLAG_NOREALLOC`, for one) record its failure
/// there, and upstream's `tjDestroy` resets it to "No error"
/// (`turbojpeg.c:668`). A caller that reads the string on another thread must
/// copy it on the owning thread first, or keep the owning thread out of the
/// library until the read is done; upstream's `errStr` has the same rule. A
/// Rust caller must not hold a `&CStr` over it across any call into the
/// library on the owning thread.
///
/// A live handle with a current error returns the handle's own message. It is
/// kept in a fixed `JMSG_LENGTH_MAX` array, as upstream's `this->errStr`
/// (`turbojpeg.c:109`), so the address is the same for every error on that
/// handle and stays readable until `tj3Destroy`. A later error rewrites the
/// text in place, cut to 199 bytes; a successful call leaves it, so a pointer
/// taken before the success still reads the error, as stock `tjbench`
/// expects (`tjbench.c:65-85`). The same thread rule applies: read it on
/// another thread only while no call on the handle is running, and a Rust
/// caller must not hold a `&CStr` over it across a call on the handle.
///
/// A live handle with no current error returns the calling thread's writable
/// "No error" array, so a caller may edit it in place as upstream's `char *`
/// allows. It is shared by every such handle on the thread, and `tjDestroy`
/// of any handle on the thread resets it, as upstream's resets the thread's
/// `errStr`: read it on another thread only while the owning thread is not
/// in `tjDestroy`, and a Rust caller must not hold a `&CStr` over it across
/// one. A handle has no current error before its first error and after a call
/// that clears it. Upstream returns
/// the instance array only on the first call after an instance error
/// (`isInstanceError`, `:682-684`) and the thread's `errStr` otherwise, and
/// every entry point but `tj3Get` and `tj3GetErrorCode` clears the flag. The
/// shim returns the handle's message on every call until a clearing call,
/// and `tj3Get`, `tj3GetErrorCode` and the image I/O functions do not clear
/// it (P4-330).
///
/// # Safety
///
/// C ABI entry point. `handle` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3GetErrorStr(handle: *mut c_void) -> *const c_char {
    crate::unwind_guard!(crate::error_str::no_current_error_ptr(), {
        if handle.is_null() {
            return crate::bufsize::no_handle_error_ptr();
        }
        // SAFETY: a non-NULL `handle` is a live `TjInstance` from `tj3Init`,
        // per the pointer contract above. The reference is used only to read
        // the flag and copy out the block's pointer.
        let inst: &mut TjInstance = unsafe { &mut *(handle as *mut TjInstance) };
        if inst.is_instance_error {
            // The block's own pointer, not one derived from `inst`: see
            // `InstanceErrorStr`.
            inst.last_error.as_ptr()
        } else {
            crate::error_str::no_current_error_ptr()
        }
    })
}

/// `tj3GetErrorCode(handle)` — return the last error severity.
///
/// Returns `TJERR_FATAL=1` after a failure and `TJERR_WARNING=0` after a
/// warning. With no current error (a fresh handle, or after a call that
/// clears the error state) it returns 0, where upstream returns
/// `TJERR_FATAL` (P4-332). `tj3Get` leaves the value. A NULL handle is
/// treated as fatal.
///
/// # Safety
///
/// C ABI entry point. `handle` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3GetErrorCode(handle: *mut c_void) -> c_int {
    crate::unwind_guard!(TJERR_FATAL, {
        if handle.is_null() {
            return TJERR_FATAL;
        }
        let inst: &mut TjInstance = unsafe { &mut *(handle as *mut TjInstance) };
        inst.last_error_code
    })
}

/// `tj3GetICCProfile(handle, **iccBuf, *iccSize) -> int`.
///
/// Returns the ICC profile (if any) associated with the TurboJPEG instance.
/// The handle accumulates an ICC profile in two ways:
///   * `tj3SetICCProfile` writes one in for subsequent encodes/transforms.
///   * `tj3DecompressHeader` extracts one from the source JPEG via the
///     existing `inst.inner.icc_profile()` path (P3-2 / P3-5 closure;
///     `Image.icc_profile()` is wired end-to-end).
///
/// Contract (mirrors `references/libjpeg-turbo/src/turbojpeg.h:1995`,
/// P4-7 alignment 2026-05-17):
/// `iccSize` is required (NULL → -1, fatal). When `iccBuf == NULL` the
/// call is query-only and only `*iccSize` is populated; otherwise
/// `*iccBuf` is set to a fresh `tj3Alloc`-style libc allocation that the
/// caller must free with `tj3Free`, and `*iccSize` reflects the byte
/// count. When no ICC is available the function writes `*iccSize = 0`
/// (and `*iccBuf = NULL` when the buffer pointer is non-NULL), records
/// a non-fatal warning via `inst.set_error(..., TJERR_WARNING)`, and
/// returns -1 — matching upstream `tj3GetICCProfile` exactly. Callers
/// that only check `return == -1` see the same "no ICC" signal as
/// before; callers that inspect `tj3GetErrorCode()` after a -1 now
/// distinguish `TJERR_WARNING` (no ICC) from `TJERR_FATAL` (real error).
///
/// # Safety
///
/// C ABI entry point. `handle`, `icc_buf`, `icc_size` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3GetICCProfile(
    handle: *mut c_void,
    icc_buf: *mut *mut u8,
    icc_size: *mut usize,
) -> c_int {
    crate::unwind_guard!(-1, {
        // Defined outside the `unsafe` block below so the body's own `unsafe`
        // blocks stay meaningful rather than nesting inside a blanket one.
        let body = |inst: &mut TjInstance| -> c_int {
            {
                if icc_size.is_null() {
                    inst.set_error("tj3GetICCProfile: iccSize is NULL", TJERR_FATAL);
                    return -1;
                }
                let icc: Option<&[u8]> = inst.inner.icc_profile();
                // SAFETY: caller guarantees the out-pointers are valid for write.
                unsafe {
                    match icc {
                        Some(bytes) => {
                            *icc_size = bytes.len();
                            if !icc_buf.is_null() {
                                let out: *mut u8 = crate::alloc::libc_from_slice(bytes);
                                if out.is_null() && !bytes.is_empty() {
                                    inst.set_error("tj3GetICCProfile: out-of-memory", TJERR_FATAL);
                                    return -1;
                                }
                                *icc_buf = out;
                            }
                        }
                        None => {
                            *icc_size = 0;
                            if !icc_buf.is_null() {
                                *icc_buf = std::ptr::null_mut();
                            }
                            // P4-7 (2026-05-17): upstream `tj3GetICCProfile`
                            // returns -1 with `TJERR_WARNING` when no ICC is
                            // captured. Record the warning so a caller that
                            // inspects `tj3GetErrorCode()` distinguishes "no
                            // ICC" from a fatal failure, and return -1 to
                            // match the documented contract.
                            inst.set_error(
                                "tj3GetICCProfile: no ICC profile captured",
                                TJERR_WARNING,
                            );
                            return -1;
                        }
                    }
                }
                inst.clear_error();
                0
            }
        };

        // SAFETY: `with_handle` NULL-checks; the caller owns handle validity
        // and exclusivity per its contract.
        unsafe { with_handle(handle, body) }.unwrap_or(-1)
    })
}

/// `tj3SetICCProfile(handle, *iccBuf, iccSize) -> int`.
///
/// Associates an ICC profile with the TurboJPEG instance so subsequent
/// encode/transform calls embed it as APP2 chunks. `iccBuf == NULL`
/// AND `iccSize == 0` clears the stored profile (mirrors upstream
/// `references/libjpeg-turbo/src/turbojpeg.h:1511`).
///
/// # Safety
///
/// C ABI entry point. `handle`, `icc_buf` must satisfy the crate-level
/// [pointer contract](crate#pointer-contract): valid for the whole call,
/// correctly aligned, large enough for the accesses described above, and
/// not aliased by another live reference. A pointer this function documents as
/// optional may be null; any other null is reported through the documented
/// error value rather than dereferenced.
#[no_mangle]
pub unsafe extern "C" fn tj3SetICCProfile(
    handle: *mut c_void,
    icc_buf: *mut u8,
    icc_size: usize,
) -> c_int {
    crate::unwind_guard!(-1, {
        // Defined outside the `unsafe` block below — see `tj3GetICCProfile`.
        let body = |inst: &mut TjInstance| -> c_int {
            {
                // Upstream `tj3SetICCProfile` clears the stored profile whenever
                // `iccBuf == NULL` regardless of `iccSize`. The earlier "iccBuf is
                // NULL but iccSize > 0 → reject" path was over-strict and meant a
                // caller passing NULL to remove a previously set profile would
                // continue to see the stale profile embedded in subsequent
                // compressions (codex review of d4c28b1).
                if icc_buf.is_null() || icc_size == 0 {
                    inst.inner.set_icc_profile(None);
                } else {
                    // SAFETY: non-NULL pointer with positive length, validated above.
                    let bytes: &[u8] = unsafe { std::slice::from_raw_parts(icc_buf, icc_size) };
                    inst.inner.set_icc_profile(Some(bytes.to_vec()));
                }
                inst.clear_error();
                0
            }
        };

        // SAFETY: as `tj3GetICCProfile` above.
        unsafe { with_handle(handle, body) }.unwrap_or(-1)
    })
}

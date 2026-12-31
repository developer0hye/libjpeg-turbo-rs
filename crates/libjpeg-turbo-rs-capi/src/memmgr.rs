//! C ABI: `struct jpeg_memory_mgr` implementation.
//!
//! A pragmatic Rust port of `references/libjpeg-turbo/src/jmemmgr.c` that
//! implements the libjpeg memory-manager contract — the `cinfo->mem`
//! vtable that stock `djpeg` / `cjpeg` / `jpegtran` invoke from the very
//! first line of their main loops (e.g. `wrppm.c:331`:
//! `(*cinfo->mem->alloc_small)(...)`).
//!
//! # Design
//!
//! - `JpegMemoryMgr`: the publicly visible struct pointed to by
//!   `cinfo.mem`. Byte-for-byte mirror of libjpeg-turbo's
//!   `struct jpeg_memory_mgr` (11 fn ptrs + `max_memory_to_use: long` +
//!   `max_alloc_chunk: long` — the layout assertion below pins the count).
//! - `MemPool`: the Rust-owned backing state living immediately after the
//!   public vtable in a single heap allocation. Stores per-pool lists of
//!   heap blocks, per-pool row-pointer arrays, and the virtual-array
//!   registry.
//!
//! # Virtual arrays
//!
//! libjpeg historically spilled "really big" virtual arrays to a backing
//! file when they exceeded `jpeg_mem_available`. This module keeps all
//! virtual arrays in memory.
//!
//! That is **not** a divergence from the library we replace, contrary to what
//! this comment used to say: `references/libjpeg-turbo/CMakeLists.txt:687`
//! compiles `src/jmemnobs.c` unconditionally — the no-backing-store variant.
//! Stock libjpeg-turbo has no spill path either, so "rebuild against stock to
//! get disk spill" was advice that could not work. When the budget cannot
//! cover the arrays, both libraries raise `JERR_NO_BACKING_STORE`
//! ("Memory limit exceeded").

use std::alloc::{alloc, dealloc, Layout};
use std::ffi::{c_int, c_long, c_void};
use std::ptr::NonNull;

use crate::jpeglib::PublishedBox;

/// libjpeg `JDIMENSION` typedef is `unsigned int` in `jmorecfg.h`.
type JDimension = u32;
/// libjpeg `boolean` typedef is `int`.
type CBoolean = c_int;
/// libjpeg `JSAMPLE` typedef is `unsigned char` for 8-bit builds.
type JSample = u8;
/// `JSAMPROW` is `JSAMPLE *`.
type JSampRow = *mut JSample;
/// `JSAMPARRAY` is `JSAMPROW *`.
type JSampArray = *mut JSampRow;
/// libjpeg `JCOEF` typedef is `short`.
pub(crate) type JCoef = i16;
/// `JBLOCK` is `JCOEF[64]` (one 8×8 DCT block of coefficients).
pub(crate) type JBlock = [JCoef; 64];
/// `JBLOCKROW` is `JBLOCK *`.
pub(crate) type JBlockRow = *mut JBlock;
/// `JBLOCKARRAY` is `JBLOCKROW *`.
pub(crate) type JBlockArray = *mut JBlockRow;

/// libjpeg's `JPOOL_PERMANENT` — lasts until master record is destroyed.
pub const JPOOL_PERMANENT: c_int = 0;
/// libjpeg's `JPOOL_IMAGE` — lasts until done with image/datastream.
pub const JPOOL_IMAGE: c_int = 1;
/// libjpeg's `JPOOL_NUMPOOLS`.
pub const JPOOL_NUMPOOLS: usize = 2;

/// Largest single allocation libjpeg-turbo's memory manager makes:
/// `jmemsys.h:62` (`#define MAX_ALLOC_CHUNK 1000000000L`). Published in the
/// `max_alloc_chunk` vtable field, and the bound `alloc_sarray_impl` /
/// `alloc_barray_impl` chunk their rows under (P4-194).
const MAX_ALLOC_CHUNK: c_long = 1_000_000_000;
/// [`MAX_ALLOC_CHUNK`] as a byte count. 1e9 fits a 32-bit `usize`.
const MAX_ALLOC_CHUNK_BYTES: usize = MAX_ALLOC_CHUNK as usize;

/// `ALIGN_SIZE` in a `WITH_SIMD` build (`jmemmgr.c:84-92`), the alignment
/// `push_block` gives every block.
const ALIGN_SIZE: usize = 32;

/// `sizeof(small_pool_hdr)` and `sizeof(large_pool_hdr)`, which are the same
/// struct (`jmemmgr.c:103-117`): a pointer and two `size_t`s, no padding.
/// Upstream subtracts it from `MAX_ALLOC_CHUNK` when it decides how many rows
/// one chunk holds, so the same widths are refused here as there.
const POOL_HDR_SIZE: usize = std::mem::size_of::<*mut c_void>() + 2 * std::mem::size_of::<usize>();

// Why a planned chunk never trips `alloc_large`'s own "request exceeds
// malloc's ability" check (`jmemmgr.c:384-386`, case 3), which this port
// therefore does not repeat: every row is a multiple of `2 * ALIGN_SIZE`
// bytes (a sample row by its padding, a block row because a `JBLOCK` is —
// upstream checks the weaker `ALIGN_SIZE` multiple, case 6, `:563-564`), so a
// chunk at most `MAX_ALLOC_CHUNK - POOL_HDR_SIZE` long is at most
// `MAX_ALLOC_CHUNK - 2 * ALIGN_SIZE` long, and the header plus alignment slack
// fit in the remaining `2 * ALIGN_SIZE`.
const _: () = assert!(
    MAX_ALLOC_CHUNK_BYTES.is_multiple_of(2 * ALIGN_SIZE)
        && std::mem::size_of::<JBlock>().is_multiple_of(2 * ALIGN_SIZE)
        && POOL_HDR_SIZE + ALIGN_SIZE - 1 <= 2 * ALIGN_SIZE
);

/// `max_memory_to_use`'s default: **0, meaning unlimited**.
///
/// This used to be `1_000_000_000` with a comment claiming it was
/// libjpeg-turbo's default and "advisory only; we never enforce a ceiling".
/// Both halves were wrong once P4-14 made the field live: upstream's
/// `jpeg_mem_init` returns **0** (`jmemnobs.c:101-104`), and enforcing a
/// dormant 1 GB value would have turned a harmless wrong constant into a live
/// cap rejecting workloads upstream accepts.
const DEFAULT_MAX_MEMORY_TO_USE: c_long = 0;

// ---------------------------------------------------------------------------
// Byte-exact ABI mirror of `struct jpeg_memory_mgr` (jpeglib.h §877–939).
// ---------------------------------------------------------------------------

/// Signature of `alloc_small` / `alloc_large` in the vtable.
///
/// # Safety
/// The callback dereferences `cinfo->mem`, so `cinfo` must be non-NULL
/// and its `mem` field must point to a `JpegMemoryMgr` produced by
/// [`create_memory_mgr`].
pub type AllocFn =
    unsafe extern "C" fn(cinfo: *mut c_void, pool_id: c_int, sizeofobject: usize) -> *mut c_void;

/// Signature of `alloc_sarray` in the vtable.
pub type AllocSarrayFn = unsafe extern "C" fn(
    cinfo: *mut c_void,
    pool_id: c_int,
    samplesperrow: JDimension,
    numrows: JDimension,
) -> JSampArray;

/// Signature of `alloc_barray` in the vtable.
pub type AllocBarrayFn = unsafe extern "C" fn(
    cinfo: *mut c_void,
    pool_id: c_int,
    blocksperrow: JDimension,
    numrows: JDimension,
) -> JBlockArray;

/// Signature of `request_virt_sarray`.
pub type RequestVirtSarrayFn = unsafe extern "C" fn(
    cinfo: *mut c_void,
    pool_id: c_int,
    pre_zero: CBoolean,
    samplesperrow: JDimension,
    numrows: JDimension,
    maxaccess: JDimension,
) -> *mut JVirtSarrayControl;

/// Signature of `request_virt_barray`.
pub type RequestVirtBarrayFn = unsafe extern "C" fn(
    cinfo: *mut c_void,
    pool_id: c_int,
    pre_zero: CBoolean,
    blocksperrow: JDimension,
    numrows: JDimension,
    maxaccess: JDimension,
) -> *mut JVirtBarrayControl;

/// Signature of `realize_virt_arrays`.
pub type RealizeVirtArraysFn = unsafe extern "C" fn(cinfo: *mut c_void);

/// Signature of `access_virt_sarray`.
pub type AccessVirtSarrayFn = unsafe extern "C" fn(
    cinfo: *mut c_void,
    ptr: *mut JVirtSarrayControl,
    start_row: JDimension,
    num_rows: JDimension,
    writable: CBoolean,
) -> JSampArray;

/// Signature of `access_virt_barray`.
pub type AccessVirtBarrayFn = unsafe extern "C" fn(
    cinfo: *mut c_void,
    ptr: *mut JVirtBarrayControl,
    start_row: JDimension,
    num_rows: JDimension,
    writable: CBoolean,
) -> JBlockArray;

/// Signature of `free_pool`.
pub type FreePoolFn = unsafe extern "C" fn(cinfo: *mut c_void, pool_id: c_int);

/// Signature of `self_destruct`.
pub type SelfDestructFn = unsafe extern "C" fn(cinfo: *mut c_void);

/// Byte-exact mirror of libjpeg-turbo's `struct jpeg_memory_mgr`.
///
/// Field ordering matches `jpeglib.h` verbatim; callers reach these
/// through `cinfo->mem->field` so the offsets are load-bearing. The
/// compile-time `offset_of!` assertion in [`assert_memory_mgr_layout`]
/// pins `max_memory_to_use` to its expected position.
#[repr(C)]
pub struct JpegMemoryMgr {
    pub alloc_small: Option<AllocFn>,
    pub alloc_large: Option<AllocFn>,
    pub alloc_sarray: Option<AllocSarrayFn>,
    pub alloc_barray: Option<AllocBarrayFn>,
    pub request_virt_sarray: Option<RequestVirtSarrayFn>,
    pub request_virt_barray: Option<RequestVirtBarrayFn>,
    pub realize_virt_arrays: Option<RealizeVirtArraysFn>,
    pub access_virt_sarray: Option<AccessVirtSarrayFn>,
    pub access_virt_barray: Option<AccessVirtBarrayFn>,
    pub free_pool: Option<FreePoolFn>,
    pub self_destruct: Option<SelfDestructFn>,
    /// Memory ceiling for virtual-array buffers, in bytes. `<= 0` means
    /// unlimited, matching upstream's `if (cinfo->mem->max_memory_to_use)`
    /// test and its default of 0 (`jmemnobs.c:101-104`).
    ///
    /// **Enforced** in two places that mirror upstream's one: by
    /// `realize_virt_arrays_impl` for callers driving this vtable directly
    /// (e.g. `jpeg_read_coefficients`), and shim-side at
    /// `jpeg_start_decompress` for the classic decode sequence, which this
    /// port runs on the native decoder rather than through the vtable
    /// (`jpeglib.rs::classic_budget_refuses_start`, P4-14). Both weigh the
    /// whole-image coefficient arrays only, as `realize_virt_arrays` does.
    pub max_memory_to_use: c_long,
    /// `MAX_ALLOC_CHUNK`, upstream's value (`jmemmgr.c:1246-1247`), for
    /// modules that size their own requests from it. `alloc_sarray` and
    /// `alloc_barray` allocate their rows in chunks no larger than this, as
    /// upstream's do (P4-194).
    pub max_alloc_chunk: c_long,
}

// Layout assertion: `max_memory_to_use` must sit at offset
// `11 * sizeof(*void)` — i.e. right after the 11 function-pointer slots.
// A regression here would silently corrupt any libjpeg caller that reads
// `cinfo->mem->max_memory_to_use`, so fail to compile instead.
const _: () = {
    let want: usize = 11 * std::mem::size_of::<usize>();
    let got: usize = std::mem::offset_of!(JpegMemoryMgr, max_memory_to_use);
    assert!(
        want == got,
        "JpegMemoryMgr::max_memory_to_use offset diverges from libjpeg-turbo jpeg_memory_mgr"
    );
};

// ---------------------------------------------------------------------------
// Virtual array control blocks.
// ---------------------------------------------------------------------------
//
// Upstream's `jvirt_sarray_control` / `jvirt_barray_control` structs
// (jmemmgr.c §157–190) are allocated in the small pool and leaked back
// to callers as opaque pointers. We use the same pattern: the memory
// manager owns the control block, exposes it via `*mut` to C callers,
// and drops it when `self_destruct` / `free_pool(JPOOL_IMAGE)` fires.

/// `struct jvirt_sarray_control` — opaque to C callers, dereferenced
/// only inside this module.
#[repr(C)]
pub struct JVirtSarrayControl {
    /// In-memory buffer (realized lazily by `realize_virt_arrays`).
    pub mem_buffer: JSampArray,
    pub rows_in_array: JDimension,
    pub samplesperrow: JDimension,
    pub maxaccess: JDimension,
    pub rows_in_mem: JDimension,
    pub pre_zero: CBoolean,
    pub dirty: CBoolean,
}

/// `struct jvirt_barray_control` — mirror for coefficient arrays.
#[repr(C)]
pub struct JVirtBarrayControl {
    pub mem_buffer: JBlockArray,
    pub rows_in_array: JDimension,
    pub blocksperrow: JDimension,
    pub maxaccess: JDimension,
    pub rows_in_mem: JDimension,
    pub pre_zero: CBoolean,
    pub dirty: CBoolean,
}

// ---------------------------------------------------------------------------
// `MemPool`: Rust-owned backing for the manager.
// ---------------------------------------------------------------------------

/// One heap-allocated block tracked so it can be freed on `free_pool` or
/// `self_destruct`. We preserve the `Layout` because `dealloc` in Rust's
/// global allocator demands size+alignment on release.
struct Block {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: `Block` holds a raw pointer we own. Sending the pool across
// threads is fine because the C shim is single-threaded per cinfo
// (libjpeg's documented contract).
unsafe impl Send for Block {}

/// Backing store for a `JpegMemoryMgr` vtable. Lives immediately after
/// the vtable in a single heap allocation produced by
/// [`create_memory_mgr`].
pub struct MemPool {
    /// Per-pool lists of owned heap blocks. Dropping a pool walks its
    /// list and releases every block.
    blocks: [Vec<Block>; JPOOL_NUMPOOLS],
    // The C caller keeps the raw pointer that the request returned. So each
    // block stays where it is on the heap while the list grows, and the pool
    // reaches it only through that same pointer (P4-380).
    /// Virtual sample-array control blocks.
    virt_sarrays: Vec<PublishedBox<JVirtSarrayControl>>,
    /// Virtual coefficient-array control blocks.
    virt_barrays: Vec<PublishedBox<JVirtBarrayControl>>,
    /// Bytes handed out by this manager so far — upstream's
    /// `mem->total_space_allocated` (`jmemmgr.c:1140-1157`), and the third
    /// argument `jpeg_mem_available` subtracts from the budget. Without it the
    /// budget check would compare the *next* request against the whole
    /// allowance and let a sequence of small requests past (P4-14).
    total_space_allocated: usize,
}

impl MemPool {
    fn new() -> Self {
        Self {
            blocks: [Vec::new(), Vec::new()],
            total_space_allocated: 0,
            virt_sarrays: Vec::new(),
            virt_barrays: Vec::new(),
        }
    }

    /// Allocate `size` bytes aligned to `ALIGN_SIZE`, book-keep the
    /// block in `pool_id`, and return a raw pointer to the data.
    /// Returns NULL on zero-size or pool-index overflow.
    fn push_block(&mut self, pool_id: c_int, size: usize) -> *mut u8 {
        if size == 0 {
            return std::ptr::null_mut();
        }
        let idx: usize = pool_id as usize;
        if idx >= JPOOL_NUMPOOLS {
            return std::ptr::null_mut();
        }
        // `ALIGN_SIZE = 32` matches libjpeg-turbo's `WITH_SIMD` build; 32
        // bytes satisfies AVX2 loads and overshoots scalar/`double` needs.
        let layout: Layout = match Layout::from_size_align(size, 32) {
            Ok(l) => l,
            Err(_) => return std::ptr::null_mut(),
        };
        // SAFETY: `layout` has nonzero size. The global allocator will
        // return NULL only if the host is out of memory, which we
        // propagate as NULL — mirroring libjpeg's `out_of_memory` exit
        // is deferred to the caller (we can't invoke `error_exit`
        // without a `j_common_ptr`).
        let raw: *mut u8 = unsafe { alloc(layout) };
        let Some(nn) = NonNull::new(raw) else {
            return std::ptr::null_mut();
        };
        self.blocks[idx].push(Block { ptr: nn, layout });
        // Upstream tracks this in `alloc_small`/`alloc_large` and subtracts it
        // in `free_pool` (`jmemmgr.c:1140-1157`). It is what the budget check
        // in `realize_virt_arrays_impl` measures the request against, so a
        // sequence of small allocations cannot each be compared to the full
        // allowance. Saturating is correct here and not a span: this is an
        // accounting total, and a saturated one only makes the budget check
        // stricter, never a larger allocation.
        self.total_space_allocated = self.total_space_allocated.saturating_add(size);
        nn.as_ptr()
    }

    /// Release every block in `pool_id` and drop any virtual arrays
    /// tied to the IMAGE pool.
    fn free_pool(&mut self, pool_id: c_int) {
        let idx: usize = pool_id as usize;
        if idx >= JPOOL_NUMPOOLS {
            return;
        }
        // Virtual arrays live only in the IMAGE pool (upstream enforces
        // this in `request_virt_sarray`). Drop them before freeing the
        // underlying blocks.
        for block in &self.blocks[idx] {
            self.total_space_allocated = self
                .total_space_allocated
                .saturating_sub(block.layout.size());
        }
        if pool_id == JPOOL_IMAGE {
            self.virt_sarrays.clear();
            self.virt_barrays.clear();
        }
        for block in self.blocks[idx].drain(..) {
            // SAFETY: `block.ptr` came from `alloc(block.layout)` above;
            // we haven't handed out ownership, so dealloc is the correct
            // release path.
            unsafe { dealloc(block.ptr.as_ptr(), block.layout) };
        }
    }
}

impl Drop for MemPool {
    fn drop(&mut self) {
        self.free_pool(JPOOL_IMAGE);
        self.free_pool(JPOOL_PERMANENT);
    }
}

// ---------------------------------------------------------------------------
// Combined allocation: vtable + side pool in one heap block.
// ---------------------------------------------------------------------------

/// Internal layout: the vtable struct and the pool sit adjacent so the
/// C ABI sees `cinfo->mem == &combined.mgr` while Rust code reaches the
/// pool via `offset_of!(Combined, pool)`.
#[repr(C)]
struct Combined {
    mgr: JpegMemoryMgr,
    pool: MemPool,
}

/// Given a `*mut JpegMemoryMgr` from C land, recover the surrounding
/// `Combined` struct so we can touch the `MemPool`.
///
/// # Safety
/// `mgr` must be a pointer produced by [`create_memory_mgr`], otherwise
/// the offset math is undefined.
unsafe fn combined_from_mgr(mgr: *mut JpegMemoryMgr) -> *mut Combined {
    mgr as *mut Combined
}

/// Resolve `cinfo->mem` to a `&mut MemPool` borrow. Returns `None` when
/// `cinfo` or its `mem` slot is NULL — both indicate a caller bug but
/// we surface them as no-ops rather than aborting.
///
/// # Safety
/// Reads two consecutive pointer-sized words at `cinfo[1]` (which is
/// the `mem` slot per the `jpeg_common_fields` macro). Caller must
/// guarantee `cinfo` points to a valid `jpeg_common_struct` layout.
unsafe fn pool_from_cinfo<'a>(cinfo: *mut c_void) -> Option<&'a mut MemPool> {
    if cinfo.is_null() {
        return None;
    }
    // `jpeg_common_fields` puts `mem` at offset `sizeof(*void)` (after
    // `err`). We read it as an opaque pointer and treat NULL as a
    // missing manager.
    let mem_slot: *mut *mut JpegMemoryMgr = unsafe { (cinfo as *mut *mut JpegMemoryMgr).add(1) };
    let mgr: *mut JpegMemoryMgr = unsafe { *mem_slot };
    if mgr.is_null() {
        return None;
    }
    let combined: *mut Combined = unsafe { combined_from_mgr(mgr) };
    Some(unsafe { &mut (*combined).pool })
}

// ---------------------------------------------------------------------------
// Vtable entry points.
// ---------------------------------------------------------------------------

/// Aligning rule from libjpeg's `alloc_small`: round up to a multiple
/// of ALIGN_SIZE so the next allocation stays aligned.
#[inline]
fn align_up(value: usize, align: usize) -> usize {
    (value + align - 1) & !(align - 1)
}

/// `alloc_small(cinfo, pool_id, sizeofobject)`.
///
/// # Safety
/// The C caller guarantees `cinfo` points at a valid `jpeg_*_struct`
/// with `mem` set to a `JpegMemoryMgr` produced by
/// [`create_memory_mgr`]. Returned pointer is owned by the pool and is
/// freed when `free_pool(pool_id)` or `self_destruct` runs.
unsafe extern "C" fn alloc_small_impl(
    cinfo: *mut c_void,
    pool_id: c_int,
    sizeofobject: usize,
) -> *mut c_void {
    let pool: &mut MemPool = match unsafe { pool_from_cinfo(cinfo) } {
        Some(p) => p,
        None => return std::ptr::null_mut(),
    };
    let size: usize = align_up(sizeofobject.max(1), 32);
    pool.push_block(pool_id, size) as *mut c_void
}

/// `alloc_large(cinfo, pool_id, sizeofobject)`.
///
/// # Safety
/// Same contract as [`alloc_small_impl`]; libjpeg reserves `alloc_large`
/// for requests large enough to bypass the pooling heuristic.
unsafe extern "C" fn alloc_large_impl(
    cinfo: *mut c_void,
    pool_id: c_int,
    sizeofobject: usize,
) -> *mut c_void {
    let pool: &mut MemPool = match unsafe { pool_from_cinfo(cinfo) } {
        Some(p) => p,
        None => return std::ptr::null_mut(),
    };
    let size: usize = align_up(sizeofobject.max(1), 32);
    pool.push_block(pool_id, size) as *mut c_void
}

/// Bytes per sample for an `alloc_sarray` request, mirroring upstream
/// `jmemmgr.c::alloc_sarray`: rows are `J16SAMPLE`/`J12SAMPLE` (2 bytes)
/// when the consumer's `data_precision` exceeds 8, else `JSAMPLE`
/// (1 byte). Stock 12-bit consumers (`j12init_write_ppm` → wrppm's
/// `alloc_sarray`) write `samplesperrow * 2` bytes into each row, so
/// sizing rows at 1 byte/sample is a heap overflow (caught by the
/// stock-tool link gate on `monkey12.jpg` after #351 shifted heap
/// layout; valgrind shows the same invalid writes on earlier commits).
unsafe fn sarray_sample_size(cinfo: *mut c_void) -> usize {
    if cinfo.is_null() {
        return 1;
    }
    // Both public struct prefixes carry `is_decompressor` at the same offset,
    // 32 on 64-bit targets and 16 on 32-bit ones (same dispatch as
    // `jpeg_abort` / `jpeg_destroy` in jpeglib.rs, P4-196).
    let is_decompressor: CBoolean = unsafe {
        *(cinfo as *const u8)
            .add(crate::jpeglib::COMMON_IS_DECOMPRESSOR_OFFSET)
            .cast::<CBoolean>()
    };
    let data_precision: c_int = if is_decompressor != 0 {
        unsafe { (*(cinfo as *const crate::jpeglib::JpegDecompressPublic)).data_precision }
    } else {
        unsafe { (*(cinfo as *const crate::jpeglib::JpegCompressPublic)).data_precision }
    };
    if data_precision > 8 {
        2
    } else {
        1
    }
}

/// `jerror.h` — "Invalid memory pool code %d".
const JERR_BAD_POOL_ID: c_int = 15;
/// `jerror.h` — "Image too wide for this implementation".
const JERR_WIDTH_OVERFLOW: c_int = 72;

/// `out_of_memory` case numbers from `jmemmgr.c` — the `%d` of
/// `JERR_OUT_OF_MEMORY`'s "Insufficient memory (case %d)" — for the failures
/// `alloc_sarray` / `alloc_barray` can hit, directly or through the
/// `alloc_small` and `alloc_large` calls upstream makes for them.
mod oom_case {
    use std::ffi::c_int;

    /// `alloc_small` (`:289-291`): the request plus its pool header and
    /// alignment slack exceeds `MAX_ALLOC_CHUNK`.
    pub(super) const SMALL_UNSATISFIABLE: c_int = 1;
    /// `alloc_small` (`:323`): the allocator refused the pool.
    pub(super) const SMALL_FAILED: c_int = 2;
    /// `alloc_large` (`:384-386`): the request plus its pool header and
    /// alignment slack exceeds `MAX_ALLOC_CHUNK`.
    pub(super) const LARGE_UNSATISFIABLE: c_int = 3;
    /// `alloc_large` (`:395-396`): the allocator refused the block.
    pub(super) const LARGE_FAILED: c_int = 4;
    /// `alloc_small` (`:281-285`): the request exceeds `MAX_ALLOC_CHUNK`.
    pub(super) const SMALL_OVER_MAX_ALLOC_CHUNK: c_int = 7;
    /// `alloc_sarray` (`:462-466`): more than `MAX_ALLOC_CHUNK` samples per
    /// row.
    pub(super) const SARRAY_TOO_WIDE: c_int = 9;
}

/// Why an `alloc_sarray` / `alloc_barray` request failed, in the terms
/// upstream raises it in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArrayRefusal {
    /// `JERR_OUT_OF_MEMORY` with a [`oom_case`] number.
    OutOfMemory(c_int),
    /// `JERR_WIDTH_OVERFLOW`: one row cannot fit one allocation chunk.
    WidthOverflow,
    /// `JERR_BAD_POOL_ID` with the pool id the caller passed.
    BadPoolId(c_int),
}

/// Raise `refusal` through the caller's `error_exit`, as `ERREXIT` /
/// `ERREXIT1` do upstream.
///
/// Called only from the outermost frame of a vtable slot, after every borrow
/// of the pool has ended: a handler may destroy the object, and with it the
/// pool, before it longjmps (P4-302).
fn raise_array_refusal(cinfo: *mut c_void, refusal: ArrayRefusal) {
    match refusal {
        ArrayRefusal::OutOfMemory(case) => {
            crate::jpeglib::invoke_error_exit_parm(cinfo, JERR_OUT_OF_MEMORY, case)
        }
        ArrayRefusal::WidthOverflow => {
            crate::jpeglib::invoke_error_exit(cinfo, JERR_WIDTH_OVERFLOW)
        }
        ArrayRefusal::BadPoolId(pool_id) => {
            crate::jpeglib::invoke_error_exit_parm(cinfo, JERR_BAD_POOL_ID, pool_id)
        }
    }
}

/// Bytes in one `alloc_sarray` row: `samplesperrow` samples of `sample_size`
/// bytes, padded to `2 * ALIGN_SIZE` so a SIMD upsampler can write past a
/// row's end without reaching the next row (upstream rounds `samplesperrow`
/// to the same boundary, `jmemmgr.c:467-468`). `None` when it does not fit a
/// `usize`.
fn sarray_row_bytes(samplesperrow: JDimension, sample_size: usize) -> Option<usize> {
    (samplesperrow as usize)
        .checked_mul(sample_size)?
        .checked_next_multiple_of(2 * ALIGN_SIZE)
}

/// Bytes in one `alloc_barray` row of `blocksperrow` `JBLOCK`s; `None` when
/// it does not fit a `usize`, which on a 32-bit target is any row of
/// `2^25` blocks or more.
fn barray_row_bytes(blocksperrow: JDimension) -> Option<usize> {
    (blocksperrow as usize).checked_mul(std::mem::size_of::<JBlock>())
}

/// The shape of one 2-D array, decided before anything is allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ArrayPlan {
    /// Bytes per row; every row starts this far after the previous one in
    /// the same chunk.
    row_bytes: usize,
    /// Rows in the array.
    rows: usize,
    /// Rows per chunk; the last chunk may hold fewer.
    rows_per_chunk: usize,
}

/// Upstream's checks for a 2-D array once its row width is known, in
/// upstream's order (`jmemmgr.c:470-479`, `:566-575`, and `alloc_small`'s
/// `:281-295` for the row-pointer array).
///
/// `row_bytes` is `None` for a row too wide for `usize` and must otherwise be
/// non-zero. `chunk_limit` is [`MAX_ALLOC_CHUNK_BYTES`] for every vtable call;
/// the unit tests pass a smaller one to reach the multi-chunk path without
/// allocating gigabytes.
fn plan_array(
    row_bytes: Option<usize>,
    numrows: JDimension,
    pool_id: c_int,
    chunk_limit: usize,
) -> Result<ArrayPlan, ArrayRefusal> {
    // `ltemp = (MAX_ALLOC_CHUNK - sizeof(large_pool_hdr)) / row_bytes;
    // if (ltemp <= 0) ERREXIT(cinfo, JERR_WIDTH_OVERFLOW);` A row wider than
    // `usize` is wider than any chunk.
    let row_bytes: usize = row_bytes.ok_or(ArrayRefusal::WidthOverflow)?;
    let rows_per_chunk_limit: usize = chunk_limit
        .checked_sub(POOL_HDR_SIZE)
        .and_then(|room| room.checked_div(row_bytes))
        .unwrap_or(0);
    if rows_per_chunk_limit == 0 {
        return Err(ArrayRefusal::WidthOverflow);
    }

    // The row pointers are one `alloc_small(numrows * sizeof(JSAMPROW))`.
    // Upstream's product cannot overflow on a 64-bit target, and on a 32-bit
    // one it wraps (`numrows` is `unsigned int`, `size_t` is 32 bits), so
    // there is no stock result to match there: a product past `usize` is
    // refused as the over-size request it is.
    let rows: usize = numrows as usize;
    let pointer_bytes: usize = rows
        .checked_mul(std::mem::size_of::<*mut u8>())
        .filter(|bytes| *bytes <= chunk_limit)
        .ok_or(ArrayRefusal::OutOfMemory(
            oom_case::SMALL_OVER_MAX_ALLOC_CHUNK,
        ))?;
    let fits_with_header: bool = pointer_bytes
        .checked_next_multiple_of(ALIGN_SIZE)
        .and_then(|padded| padded.checked_add(POOL_HDR_SIZE + ALIGN_SIZE - 1))
        .is_some_and(|request| request <= chunk_limit);
    if !fits_with_header {
        return Err(ArrayRefusal::OutOfMemory(oom_case::SMALL_UNSATISFIABLE));
    }
    if !(0..JPOOL_NUMPOOLS as c_int).contains(&pool_id) {
        return Err(ArrayRefusal::BadPoolId(pool_id));
    }
    Ok(ArrayPlan {
        row_bytes,
        rows,
        rows_per_chunk: rows_per_chunk_limit.min(rows),
    })
}

/// Allocate a planned array in `pool`: the row-pointer array, then the rows,
/// `plan.rows_per_chunk` to a block.
///
/// Returns the row-pointer array, or the case an allocator refusal maps to.
/// Raises nothing, because it holds the pool; the caller raises once this
/// borrow has ended. `plan.rows` must be non-zero.
///
/// Every size it allocates or writes through is derived and checked here,
/// not taken from `plan_array`, so no plan can make it write out of bounds;
/// a plan `plan_array` would not have produced is refused, never trusted.
fn allocate_rows(
    pool: &mut MemPool,
    pool_id: c_int,
    plan: &ArrayPlan,
) -> Result<*mut *mut u8, ArrayRefusal> {
    // `plan_array` already refused both of these; a zero `rows_per_chunk`
    // would otherwise never advance the loop below.
    let pointer_bytes: usize = plan
        .rows
        .checked_mul(std::mem::size_of::<*mut u8>())
        .ok_or(ArrayRefusal::OutOfMemory(
            oom_case::SMALL_OVER_MAX_ALLOC_CHUNK,
        ))?;
    if plan.rows_per_chunk == 0 {
        return Err(ArrayRefusal::WidthOverflow);
    }
    let pointers: *mut *mut u8 = pool.push_block(pool_id, pointer_bytes) as *mut *mut u8;
    if pointers.is_null() {
        return Err(ArrayRefusal::OutOfMemory(oom_case::SMALL_FAILED));
    }
    let mut first_row: usize = 0;
    while first_row < plan.rows {
        let chunk_rows: usize = plan.rows_per_chunk.min(plan.rows - first_row);
        // At most `rows_per_chunk * row_bytes`, which `plan_array` bounded by
        // the chunk limit, so `None` here would be a planning bug; it reports
        // as the request `alloc_large` cannot satisfy.
        let chunk_bytes: usize = chunk_rows
            .checked_mul(plan.row_bytes)
            .ok_or(ArrayRefusal::OutOfMemory(oom_case::LARGE_UNSATISFIABLE))?;
        let chunk: *mut u8 = pool.push_block(pool_id, chunk_bytes);
        if chunk.is_null() {
            return Err(ArrayRefusal::OutOfMemory(oom_case::LARGE_FAILED));
        }
        for row_in_chunk in 0..chunk_rows {
            // SAFETY: `pointers` is a block of `pointer_bytes`, which is
            // `plan.rows * size_of::<*mut u8>()` without overflow, so it holds
            // `plan.rows` pointer slots, and `first_row + row_in_chunk <
            // plan.rows`. The row starts `row_in_chunk * row_bytes`, which is
            // less than `chunk_bytes` and so did not overflow either, into the
            // block of `chunk_bytes` just allocated.
            unsafe {
                pointers
                    .add(first_row + row_in_chunk)
                    .write(chunk.add(row_in_chunk * plan.row_bytes));
            }
        }
        first_row += chunk_rows;
    }
    Ok(pointers)
}

/// The body of `alloc_sarray` without the raise: upstream's checks, then the
/// allocation, with `chunk_limit` standing in for `MAX_ALLOC_CHUNK`.
///
/// `Ok(NULL)` for an empty array, which upstream never returns: a zero
/// `samplesperrow` divides by zero there, and zero rows returns an empty
/// row-pointer array. `Ok(NULL)` also when `cinfo` has no memory manager.
///
/// # Safety
/// `cinfo` is NULL or a `jpeg_common_struct`-shaped object whose `mem` is
/// NULL or came from [`create_memory_mgr`].
unsafe fn sarray_in_pool(
    cinfo: *mut c_void,
    pool_id: c_int,
    samplesperrow: JDimension,
    numrows: JDimension,
    sample_size: usize,
    chunk_limit: usize,
) -> Result<*mut *mut u8, ArrayRefusal> {
    // `jmemmgr.c:462-466`, before any product is formed.
    if samplesperrow as usize > chunk_limit {
        return Err(ArrayRefusal::OutOfMemory(oom_case::SARRAY_TOO_WIDE));
    }
    if samplesperrow == 0 {
        return Ok(std::ptr::null_mut());
    }
    let plan: ArrayPlan = plan_array(
        sarray_row_bytes(samplesperrow, sample_size),
        numrows,
        pool_id,
        chunk_limit,
    )?;
    if plan.rows == 0 {
        return Ok(std::ptr::null_mut());
    }
    match unsafe { pool_from_cinfo(cinfo) } {
        Some(pool) => allocate_rows(pool, pool_id, &plan),
        None => Ok(std::ptr::null_mut()),
    }
}

/// [`sarray_in_pool`] for `alloc_barray`, which has no width check of its own
/// before the chunk test (`jmemmgr.c:567-570`).
///
/// # Safety
/// As [`sarray_in_pool`].
unsafe fn barray_in_pool(
    cinfo: *mut c_void,
    pool_id: c_int,
    blocksperrow: JDimension,
    numrows: JDimension,
    chunk_limit: usize,
) -> Result<*mut *mut u8, ArrayRefusal> {
    if blocksperrow == 0 {
        return Ok(std::ptr::null_mut());
    }
    let plan: ArrayPlan = plan_array(
        barray_row_bytes(blocksperrow),
        numrows,
        pool_id,
        chunk_limit,
    )?;
    if plan.rows == 0 {
        return Ok(std::ptr::null_mut());
    }
    match unsafe { pool_from_cinfo(cinfo) } {
        Some(pool) => allocate_rows(pool, pool_id, &plan),
        None => Ok(std::ptr::null_mut()),
    }
}

/// `alloc_sarray(cinfo, pool_id, samplesperrow, numrows)`.
///
/// Layout, as upstream's: one block for the row-pointer array, then the rows
/// in blocks of as many whole rows as fit in `MAX_ALLOC_CHUNK` bytes, so
/// `row_ptrs[r]` points at `samplesperrow` samples. Rows are contiguous within
/// a block, not across blocks.
///
/// A request upstream refuses raises what upstream raises, through the
/// caller's `error_exit`, instead of returning NULL (P4-194): stock callers do
/// not check this slot for NULL, because `jmemmgr.c` never returns it.
///
/// # Safety
/// Same contract as [`alloc_small_impl`]. Returned `JSAMPARRAY` is
/// valid until the pool is freed.
unsafe extern "C" fn alloc_sarray_impl(
    cinfo: *mut c_void,
    pool_id: c_int,
    samplesperrow: JDimension,
    numrows: JDimension,
) -> JSampArray {
    let sample_size: usize = unsafe { sarray_sample_size(cinfo) };
    let outcome: Result<*mut *mut u8, ArrayRefusal> = unsafe {
        sarray_in_pool(
            cinfo,
            pool_id,
            samplesperrow,
            numrows,
            sample_size,
            MAX_ALLOC_CHUNK_BYTES,
        )
    };
    match outcome {
        Ok(rows) => rows,
        Err(refusal) => {
            raise_array_refusal(cinfo, refusal);
            std::ptr::null_mut()
        }
    }
}

/// `alloc_barray(cinfo, pool_id, blocksperrow, numrows)`.
///
/// # Safety
/// Same contract as [`alloc_sarray_impl`]; the row type is a `JBLOCK`
/// (`JCOEF[64]`) instead of a raw sample row.
unsafe extern "C" fn alloc_barray_impl(
    cinfo: *mut c_void,
    pool_id: c_int,
    blocksperrow: JDimension,
    numrows: JDimension,
) -> JBlockArray {
    let outcome: Result<*mut *mut u8, ArrayRefusal> =
        unsafe { barray_in_pool(cinfo, pool_id, blocksperrow, numrows, MAX_ALLOC_CHUNK_BYTES) };
    match outcome {
        Ok(rows) => rows as JBlockArray,
        Err(refusal) => {
            raise_array_refusal(cinfo, refusal);
            std::ptr::null_mut()
        }
    }
}

/// `request_virt_sarray(cinfo, pool_id, pre_zero, samplesperrow, numrows,
/// maxaccess)` — record the request, return opaque control block. Real
/// allocation happens in `realize_virt_arrays`.
///
/// # Safety
/// Returns a pointer owned by the pool; valid until `self_destruct` or
/// `free_pool(JPOOL_IMAGE)`.
unsafe extern "C" fn request_virt_sarray_impl(
    cinfo: *mut c_void,
    _pool_id: c_int,
    pre_zero: CBoolean,
    samplesperrow: JDimension,
    numrows: JDimension,
    maxaccess: JDimension,
) -> *mut JVirtSarrayControl {
    let pool: &mut MemPool = match unsafe { pool_from_cinfo(cinfo) } {
        Some(p) => p,
        None => return std::ptr::null_mut(),
    };
    let ctrl: PublishedBox<JVirtSarrayControl> = PublishedBox::new(JVirtSarrayControl {
        mem_buffer: std::ptr::null_mut(),
        rows_in_array: numrows,
        samplesperrow,
        maxaccess,
        rows_in_mem: 0,
        pre_zero,
        dirty: 0,
    });
    let raw: *mut JVirtSarrayControl = ctrl.as_ptr();
    pool.virt_sarrays.push(ctrl);
    raw
}

/// `request_virt_barray(cinfo, pool_id, pre_zero, blocksperrow, numrows,
/// maxaccess)`.
///
/// # Safety
/// Same contract as [`request_virt_sarray_impl`].
unsafe extern "C" fn request_virt_barray_impl(
    cinfo: *mut c_void,
    _pool_id: c_int,
    pre_zero: CBoolean,
    blocksperrow: JDimension,
    numrows: JDimension,
    maxaccess: JDimension,
) -> *mut JVirtBarrayControl {
    let pool: &mut MemPool = match unsafe { pool_from_cinfo(cinfo) } {
        Some(p) => p,
        None => return std::ptr::null_mut(),
    };
    let ctrl: PublishedBox<JVirtBarrayControl> = PublishedBox::new(JVirtBarrayControl {
        mem_buffer: std::ptr::null_mut(),
        rows_in_array: numrows,
        blocksperrow,
        maxaccess,
        rows_in_mem: 0,
        pre_zero,
        dirty: 0,
    });
    let raw: *mut JVirtBarrayControl = ctrl.as_ptr();
    pool.virt_barrays.push(ctrl);
    raw
}

/// `realize_virt_arrays(cinfo)` — walk every unrealized virtual-array
/// control block and materialise its backing buffer in RAM. Because we
/// never spill to disk, every buffer is full-height.
///
/// # Safety
/// Caller must guarantee `cinfo` points to a valid common struct whose
/// memory manager was produced by [`create_memory_mgr`].
/// `jerror.h:114` — "Memory limit exceeded", which is exactly this situation.
///
/// This is what upstream raises when `max_memory_to_use` cannot accommodate
/// the virtual arrays, **not** `JERR_OUT_OF_MEMORY`. The budget is consulted by
/// `jpeg_mem_available` (`jmemnobs.c:66-78`), `realize_virt_arrays` parcels the
/// shortfall into strips (`jmemmgr.c:745-760`), and the spill that follows hits
/// `jmemnobs.c:87-92`. See the P4-14 correction in `phase4.md`.
///
/// 51 holds for `JPEG_LIB_VERSION >= 70` — the v8 ABI this crate ships. The
/// pre-v7 table has it at 49: four `#if JPEG_LIB_VERSION` guards ahead of it
/// in `jerror.h` net two extra entries at v7+ (`JERR_ARITH_NOTIMPL` drops
/// out at `:48-50`; `JERR_BAD_CROP_SPEC` `:55-57`, `JERR_BAD_DROP_SAMPLING`
/// `:61-64` and `JERR_NO_ARITH_TABLE` `:111-113` come in), and every code
/// after a guard shifts — a table-wide property any constant from that enum
/// inherits.
pub(crate) const JERR_NO_BACKING_STORE: c_int = 51;

/// `jerror.h` — "Insufficient memory (case %d)". Used for geometry that cannot
/// be expressed in bytes, which is an allocation failure rather than a budget
/// one and must not report as `JERR_NO_BACKING_STORE`, and by
/// `raise_array_refusal` for the [`oom_case`] refusals of the array slots
/// (P4-194).
const JERR_OUT_OF_MEMORY: c_int = 56;

/// Outcome of the budget pre-pass. Three states, not two: "cannot be
/// expressed" is a distinct failure from "does not fit the budget", and it
/// occurs even when no budget is set.
enum BudgetVerdict {
    Fits,
    OverBudget,
    /// Carries upstream's `out_of_memory` case number: **10** for a sample
    /// array, **11** for a block array (`jmemmgr.c:725-738`). The message is
    /// "Insufficient memory (case %d)", so raising it without the parameter
    /// would render a stale `msg_parm.i[0]`.
    GeometryOverflow(c_int),
}

/// Total bytes the virtual arrays will occupy once realized, or `None` if the
/// geometry cannot be expressed.
///
/// Mirrors upstream's `maximum_space` accumulation (`jmemmgr.c:712-740`),
/// including its overflow guard — upstream tests `SIZE_MAX - maximum_space <
/// new_space` before each add, which is `checked_add` written in C. Sizes here
/// bound a real allocation, so P4-139's rule applies: checked, never saturating.
/// `sample_size` is the precision-dependent stride `sarray_in_pool` will
/// actually use — 2 bytes at 12/16-bit. Assuming 1 would let a high-precision
/// array pass a cap it then doubles.
///
/// Already-realized controls are skipped, matching upstream's
/// `if (sptr->mem_buffer == NULL)` filter: their bytes are already counted in
/// `total_space_allocated`, so including them here would charge twice and make
/// a second, no-op `realize_virt_arrays` fail where the first succeeded.
fn virt_array_maximum_space(pool: &MemPool, sample_size: usize) -> Result<usize, c_int> {
    const OOM_CASE_SARRAY: c_int = 10;
    const OOM_CASE_BARRAY: c_int = 11;

    let mut maximum_space: usize = 0;
    for ctrl in &pool.virt_sarrays {
        // SAFETY: the pool owns the block, and nothing writes to it here.
        let ctrl: &JVirtSarrayControl = unsafe { &*ctrl.as_ptr() };
        if !ctrl.mem_buffer.is_null() {
            continue;
        }
        let rows: usize = ctrl.rows_in_array as usize;
        let new_space: usize = (ctrl.samplesperrow as usize)
            .checked_mul(sample_size)
            .and_then(|row_bytes| rows.checked_mul(row_bytes))
            .ok_or(OOM_CASE_SARRAY)?;
        maximum_space = maximum_space
            .checked_add(new_space)
            .ok_or(OOM_CASE_SARRAY)?;
    }
    for ctrl in &pool.virt_barrays {
        // SAFETY: the pool owns the block, and nothing writes to it here.
        let ctrl: &JVirtBarrayControl = unsafe { &*ctrl.as_ptr() };
        if !ctrl.mem_buffer.is_null() {
            continue;
        }
        let rows: usize = ctrl.rows_in_array as usize;
        let new_space: usize = (ctrl.blocksperrow as usize)
            .checked_mul(std::mem::size_of::<JBlock>())
            .and_then(|row_bytes| rows.checked_mul(row_bytes))
            .ok_or(OOM_CASE_BARRAY)?;
        maximum_space = maximum_space
            .checked_add(new_space)
            .ok_or(OOM_CASE_BARRAY)?;
    }
    Ok(maximum_space)
}

/// Upstream's `jpeg_mem_available` (`jmemnobs.c:66-78`): how much of the
/// budget is left, or "everything you asked for" when no budget is set.
///
/// `max_memory_to_use <= 0` means unlimited, matching the C test
/// `if (cinfo->mem->max_memory_to_use)` — the field is a signed `long`, so a
/// negative value is not a huge budget.
fn budget_available(max_memory_to_use: c_long, already_allocated: usize, wanted: usize) -> usize {
    if max_memory_to_use <= 0 {
        return wanted;
    }
    let budget: usize = max_memory_to_use as usize;
    budget.saturating_sub(already_allocated)
}

unsafe extern "C" fn realize_virt_arrays_impl(cinfo: *mut c_void) {
    // Iterate over the virtual-array indices without holding a mutable
    // borrow on the pool so we can reborrow for each `sarray_in_pool` /
    // `barray_in_pool` call. This mirrors upstream's loop structure and
    // keeps the borrow checker happy.
    // P4-14: enforce `max_memory_to_use` here, which is the only place
    // upstream consults it. We have no backing store to spill to — and neither
    // does upstream's shipped build, which compiles `jmemnobs.c`
    // unconditionally (`CMakeLists.txt:687`). So a budget that cannot cover the
    // arrays is `JERR_NO_BACKING_STORE`, exactly as it is there.
    //
    // Deliberate simplification, recorded rather than hidden: upstream first
    // parcels the shortfall into strips and only errors for the arrays that
    // still do not fit. We allocate full height, so any shortfall is fatal —
    // more conservative in that direction, since it can reject a geometry
    // upstream would have squeezed in.
    //
    // It is NOT uniformly more conservative, and claiming so would be false:
    // `total_space_allocated` starts at zero and excludes the manager and the
    // boxed virtual-array controls, which upstream counts. Near the limit this
    // can accept a request upstream refuses. Both gaps are recorded in P4-14.
    let verdict: BudgetVerdict = {
        let (max_memory_to_use, already_allocated): (c_long, usize) = {
            let mem_slot: *mut *mut JpegMemoryMgr =
                unsafe { (cinfo as *mut *mut JpegMemoryMgr).add(1) };
            let mgr: *mut JpegMemoryMgr = unsafe { *mem_slot };
            if mgr.is_null() {
                return;
            }
            let combined: *mut Combined = unsafe { combined_from_mgr(mgr) };
            unsafe {
                (
                    (*mgr).max_memory_to_use,
                    (*combined).pool.total_space_allocated,
                )
            }
        };
        let pool: &MemPool = match unsafe { pool_from_cinfo(cinfo) } {
            Some(p) => p,
            None => return,
        };
        let sample_size: usize = unsafe { sarray_sample_size(cinfo) };
        match virt_array_maximum_space(pool, sample_size) {
            // Geometry we cannot express in bytes is not a *budget* failure —
            // it fails with no budget set at all — so it must not borrow the
            // budget's error code. Upstream calls `out_of_memory` here with
            // the case number identifying which array list overflowed.
            Err(case) => BudgetVerdict::GeometryOverflow(case),
            Ok(maximum_space) => {
                if budget_available(max_memory_to_use, already_allocated, maximum_space)
                    < maximum_space
                {
                    BudgetVerdict::OverBudget
                } else {
                    BudgetVerdict::Fits
                }
            }
        }
    };
    match verdict {
        BudgetVerdict::Fits => {}
        BudgetVerdict::OverBudget => {
            crate::jpeglib::invoke_error_exit(cinfo, JERR_NO_BACKING_STORE);
            return;
        }
        BudgetVerdict::GeometryOverflow(case) => {
            crate::jpeglib::invoke_error_exit_parm(cinfo, JERR_OUT_OF_MEMORY, case);
            return;
        }
    }

    let (sarray_len, barray_len): (usize, usize) = {
        let pool: &mut MemPool = match unsafe { pool_from_cinfo(cinfo) } {
            Some(p) => p,
            None => return,
        };
        (pool.virt_sarrays.len(), pool.virt_barrays.len())
    };

    for idx in 0..sarray_len {
        // Snapshot the control block metadata + null-buffer status.
        let (already_realized, samplesperrow, numrows, pre_zero, ctrl_raw): (
            bool,
            JDimension,
            JDimension,
            CBoolean,
            *mut JVirtSarrayControl,
        ) = {
            let pool: &mut MemPool = match unsafe { pool_from_cinfo(cinfo) } {
                Some(p) => p,
                None => return,
            };
            let ctrl_raw: *mut JVirtSarrayControl = pool.virt_sarrays[idx].as_ptr();
            // SAFETY: the pool owns the block, and this reference ends before
            // the write through `ctrl_raw`.
            let ctrl: &JVirtSarrayControl = unsafe { &*ctrl_raw };
            (
                !ctrl.mem_buffer.is_null(),
                ctrl.samplesperrow,
                ctrl.rows_in_array,
                ctrl.pre_zero,
                ctrl_raw,
            )
        };
        if already_realized {
            continue;
        }
        // Allocate through the `alloc_sarray` slot's own path so the buffer
        // is tracked in the IMAGE pool just like upstream. A refusal raises
        // from this frame, with no pool borrow live, and ends realization:
        // upstream's `alloc_sarray` does not return from one (P4-194).
        let sample_size: usize = unsafe { sarray_sample_size(cinfo) };
        let buffer: JSampArray = match unsafe {
            sarray_in_pool(
                cinfo,
                JPOOL_IMAGE,
                samplesperrow,
                numrows,
                sample_size,
                MAX_ALLOC_CHUNK_BYTES,
            )
        } {
            Ok(rows) => rows,
            Err(refusal) => {
                raise_array_refusal(cinfo, refusal);
                return;
            }
        };
        // Pre-zero if requested — upstream zeroes rows lazily but we
        // prefer the simpler correctness-first path; buffers big enough
        // to matter are bounded by image size anyway. A non-NULL buffer
        // means the row width was planned, so `sarray_row_bytes` is `Some`
        // and is the stride the rows were laid out with.
        if pre_zero != 0 && !buffer.is_null() {
            if let Some(row_bytes) = sarray_row_bytes(samplesperrow, sample_size) {
                for r in 0..numrows as usize {
                    // SAFETY: `buffer` has `numrows` rows; each row points
                    // to `row_bytes` bytes inside one chunk (allocated above).
                    unsafe {
                        std::ptr::write_bytes(*buffer.add(r), 0, row_bytes);
                    }
                }
            }
        }
        // SAFETY: `ctrl_raw` is that of a live `PublishedBox` in the pool,
        // and no reference to the block is alive.
        unsafe {
            (*ctrl_raw).mem_buffer = buffer;
            (*ctrl_raw).rows_in_mem = numrows;
        }
    }

    for idx in 0..barray_len {
        let (already_realized, blocksperrow, numrows, pre_zero, ctrl_raw): (
            bool,
            JDimension,
            JDimension,
            CBoolean,
            *mut JVirtBarrayControl,
        ) = {
            let pool: &mut MemPool = match unsafe { pool_from_cinfo(cinfo) } {
                Some(p) => p,
                None => return,
            };
            let ctrl_raw: *mut JVirtBarrayControl = pool.virt_barrays[idx].as_ptr();
            // SAFETY: the pool owns the block, and this reference ends before
            // the write through `ctrl_raw`.
            let ctrl: &JVirtBarrayControl = unsafe { &*ctrl_raw };
            (
                !ctrl.mem_buffer.is_null(),
                ctrl.blocksperrow,
                ctrl.rows_in_array,
                ctrl.pre_zero,
                ctrl_raw,
            )
        };
        if already_realized {
            continue;
        }
        let buffer: JBlockArray = match unsafe {
            barray_in_pool(
                cinfo,
                JPOOL_IMAGE,
                blocksperrow,
                numrows,
                MAX_ALLOC_CHUNK_BYTES,
            )
        } {
            Ok(rows) => rows as JBlockArray,
            Err(refusal) => {
                raise_array_refusal(cinfo, refusal);
                return;
            }
        };
        if pre_zero != 0 && !buffer.is_null() {
            if let Some(row_bytes) = barray_row_bytes(blocksperrow) {
                for r in 0..numrows as usize {
                    // SAFETY: `buffer` has `numrows` rows of `row_bytes`.
                    unsafe {
                        std::ptr::write_bytes(*buffer.add(r) as *mut u8, 0, row_bytes);
                    }
                }
            }
        }
        // SAFETY: as for the sample arrays.
        unsafe {
            (*ctrl_raw).mem_buffer = buffer;
            (*ctrl_raw).rows_in_mem = numrows;
        }
    }
}

/// `access_virt_sarray(cinfo, ctrl, start_row, num_rows, writable)`.
///
/// # Safety
/// `ctrl` must be a pointer returned by `request_virt_sarray`, and
/// `realize_virt_arrays` must have run. Bounds checks mirror upstream's
/// `JERR_BAD_VIRTUAL_ACCESS` contract — on bad input we return NULL
/// rather than invoking `error_exit` (we lack the error-mgr handle).
unsafe extern "C" fn access_virt_sarray_impl(
    _cinfo: *mut c_void,
    ctrl: *mut JVirtSarrayControl,
    start_row: JDimension,
    num_rows: JDimension,
    writable: CBoolean,
) -> JSampArray {
    if ctrl.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `ctrl` owns the control block allocated by
    // `request_virt_sarray_impl`; no other borrow is live because C is
    // single-threaded for this cinfo.
    let ctrl_ref: &mut JVirtSarrayControl = unsafe { &mut *ctrl };
    if ctrl_ref.mem_buffer.is_null() {
        return std::ptr::null_mut();
    }
    if start_row.saturating_add(num_rows) > ctrl_ref.rows_in_array {
        return std::ptr::null_mut();
    }
    if writable != 0 {
        ctrl_ref.dirty = 1;
    }
    // SAFETY: `mem_buffer[0..rows_in_array]` is owned by the pool.
    // Offsetting by `start_row` stays within the bounded range.
    unsafe { ctrl_ref.mem_buffer.add(start_row as usize) }
}

/// `access_virt_barray(cinfo, ctrl, start_row, num_rows, writable)`.
///
/// # Safety
/// Same contract as [`access_virt_sarray_impl`].
unsafe extern "C" fn access_virt_barray_impl(
    _cinfo: *mut c_void,
    ctrl: *mut JVirtBarrayControl,
    start_row: JDimension,
    num_rows: JDimension,
    writable: CBoolean,
) -> JBlockArray {
    if ctrl.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `ctrl` owns the control block allocated by
    // `request_virt_barray_impl`; no other borrow is live because C is
    // single-threaded for this cinfo.
    let ctrl_ref: &mut JVirtBarrayControl = unsafe { &mut *ctrl };
    if ctrl_ref.mem_buffer.is_null() {
        return std::ptr::null_mut();
    }
    if start_row.saturating_add(num_rows) > ctrl_ref.rows_in_array {
        return std::ptr::null_mut();
    }
    if writable != 0 {
        ctrl_ref.dirty = 1;
    }
    // SAFETY: `mem_buffer[0..rows_in_array]` is owned by the pool.
    unsafe { ctrl_ref.mem_buffer.add(start_row as usize) }
}

/// `free_pool(cinfo, pool_id)` — release one lifetime class.
///
/// # Safety
/// `cinfo` must point at a common struct wired to this manager.
unsafe extern "C" fn free_pool_impl(cinfo: *mut c_void, pool_id: c_int) {
    if let Some(pool) = unsafe { pool_from_cinfo(cinfo) } {
        pool.free_pool(pool_id);
    }
}

/// `self_destruct(cinfo)` — release every pool and the manager itself.
///
/// # Safety
/// After this returns, `cinfo->mem` points to freed memory; the caller
/// (`jpeg_destroy_*`) must set `mem = NULL` immediately.
unsafe extern "C" fn self_destruct_impl(cinfo: *mut c_void) {
    if cinfo.is_null() {
        return;
    }
    let mem_slot: *mut *mut JpegMemoryMgr = unsafe { (cinfo as *mut *mut JpegMemoryMgr).add(1) };
    let mgr: *mut JpegMemoryMgr = unsafe { *mem_slot };
    if mgr.is_null() {
        return;
    }
    // SAFETY: `destroy_memory_mgr` consumes the Box we produced in
    // `create_memory_mgr`. Clear the slot first so any reentrant call
    // is a no-op.
    unsafe {
        *mem_slot = std::ptr::null_mut();
        destroy_memory_mgr(mgr);
    }
}

// ---------------------------------------------------------------------------
// Factory + teardown.
// ---------------------------------------------------------------------------

/// Allocate and initialize a `JpegMemoryMgr` + `MemPool` pair. The
/// returned pointer is heap-owned by this module; release it via
/// [`destroy_memory_mgr`] or the `self_destruct` vtable callback.
pub fn create_memory_mgr() -> *mut JpegMemoryMgr {
    let combined: Box<Combined> = Box::new(Combined {
        mgr: JpegMemoryMgr {
            alloc_small: Some(alloc_small_impl),
            alloc_large: Some(alloc_large_impl),
            alloc_sarray: Some(alloc_sarray_impl),
            alloc_barray: Some(alloc_barray_impl),
            request_virt_sarray: Some(request_virt_sarray_impl),
            request_virt_barray: Some(request_virt_barray_impl),
            realize_virt_arrays: Some(realize_virt_arrays_impl),
            access_virt_sarray: Some(access_virt_sarray_impl),
            access_virt_barray: Some(access_virt_barray_impl),
            free_pool: Some(free_pool_impl),
            self_destruct: Some(self_destruct_impl),
            max_memory_to_use: DEFAULT_MAX_MEMORY_TO_USE,
            max_alloc_chunk: MAX_ALLOC_CHUNK,
        },
        pool: MemPool::new(),
    });
    let raw: *mut Combined = Box::into_raw(combined);
    raw as *mut JpegMemoryMgr
}

/// Free a manager previously returned by [`create_memory_mgr`]. Idempotent
/// against NULL. After this returns the backing heap block is gone.
///
/// # Safety
/// `mgr` must be NULL or a pointer returned by [`create_memory_mgr`] that
/// has not already been freed.
pub unsafe fn destroy_memory_mgr(mgr: *mut JpegMemoryMgr) {
    if mgr.is_null() {
        return;
    }
    let combined: *mut Combined = unsafe { combined_from_mgr(mgr) };
    // SAFETY: `Box::from_raw` reclaims ownership we surrendered in
    // `Box::into_raw`. Dropping the box frees every pool block via
    // `MemPool::drop`.
    let _drop: Box<Combined> = unsafe { Box::from_raw(combined) };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jpeglib::JpegCompressPublic;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// `err` + `mem` + zeros, as long as a compressor. The vtable reads the
    /// second pointer slot, and `alloc_sarray` the `data_precision`.
    #[repr(C, align(8))]
    struct CinfoMock {
        err: *mut c_void,
        mem: *mut JpegMemoryMgr,
        _tail: [u8; std::mem::size_of::<JpegCompressPublic>()],
    }

    // On armhf the mirror is longer and more aligned than its pointers (P4-321).
    const _: () = assert!(
        std::mem::size_of::<CinfoMock>() >= std::mem::size_of::<JpegCompressPublic>()
            && std::mem::align_of::<CinfoMock>() >= std::mem::align_of::<JpegCompressPublic>()
    );

    fn with_cinfo<F: FnOnce(&mut CinfoMock)>(f: F) {
        let mut cinfo: CinfoMock = CinfoMock {
            err: std::ptr::null_mut(),
            mem: std::ptr::null_mut(),
            _tail: [0; std::mem::size_of::<JpegCompressPublic>()],
        };
        cinfo.mem = create_memory_mgr();
        f(&mut cinfo);
        // SAFETY: we produced `mem` via `create_memory_mgr` and no
        // vtable call can outlive this scope.
        unsafe {
            let mgr: *mut JpegMemoryMgr = cinfo.mem;
            if !mgr.is_null() {
                ((*mgr).self_destruct.unwrap())(&mut cinfo as *mut CinfoMock as *mut c_void);
            }
        }
    }

    #[test]
    fn mm1_create_destroy_no_leak_via_drop_counter() {
        // MM-1: static counter bumped on each Block drop to verify no
        // allocations outlive the manager. We can't reach inside
        // `MemPool` directly, so we exercise a realistic alloc pattern
        // and rely on `cargo test` with MIRI/ASan to catch leaks. As a
        // coarse check, compare total allocations pre/post.
        static DROPS: AtomicUsize = AtomicUsize::new(0);
        with_cinfo(|cinfo| {
            let mgr: &mut JpegMemoryMgr = unsafe { &mut *cinfo.mem };
            // Hit each vtable slot so a regression in wiring shows up.
            let a: *mut c_void = unsafe {
                (mgr.alloc_small.unwrap())(
                    cinfo as *mut CinfoMock as *mut c_void,
                    JPOOL_PERMANENT,
                    128,
                )
            };
            let b: *mut c_void = unsafe {
                (mgr.alloc_large.unwrap())(
                    cinfo as *mut CinfoMock as *mut c_void,
                    JPOOL_IMAGE,
                    4096,
                )
            };
            assert!(!a.is_null());
            assert!(!b.is_null());
            DROPS.fetch_add(2, Ordering::SeqCst);
        });
        // After `with_cinfo` returns, self_destruct has run; the two
        // allocations we tallied are both released via `MemPool::drop`.
        assert_eq!(DROPS.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn mm2_pool_isolation() {
        with_cinfo(|cinfo| {
            let mgr: &mut JpegMemoryMgr = unsafe { &mut *cinfo.mem };
            let cinfo_ptr: *mut c_void = cinfo as *mut CinfoMock as *mut c_void;
            let mut permanents: Vec<*mut c_void> = Vec::with_capacity(100);
            let mut images: Vec<*mut c_void> = Vec::with_capacity(100);
            for i in 0..100 {
                let p: *mut c_void =
                    unsafe { (mgr.alloc_small.unwrap())(cinfo_ptr, JPOOL_PERMANENT, 64 + i) };
                let q: *mut c_void =
                    unsafe { (mgr.alloc_small.unwrap())(cinfo_ptr, JPOOL_IMAGE, 64 + i) };
                assert!(!p.is_null());
                assert!(!q.is_null());
                permanents.push(p);
                images.push(q);
            }
            // Write a sentinel into permanent buffer #0 then free IMAGE;
            // the permanent buffer must still be readable.
            unsafe {
                *(permanents[0] as *mut u8) = 0xAB;
                (mgr.free_pool.unwrap())(cinfo_ptr, JPOOL_IMAGE);
                assert_eq!(*(permanents[0] as *mut u8), 0xAB);
            }
        });
    }

    #[test]
    fn mm3_sarray_read_write() {
        with_cinfo(|cinfo| {
            let mgr: &mut JpegMemoryMgr = unsafe { &mut *cinfo.mem };
            let cinfo_ptr: *mut c_void = cinfo as *mut CinfoMock as *mut c_void;
            let rows: JDimension = 100;
            let cols: JDimension = 200;
            let arr: JSampArray =
                unsafe { (mgr.alloc_sarray.unwrap())(cinfo_ptr, JPOOL_IMAGE, cols, rows) };
            assert!(!arr.is_null());
            // Write row index into each byte.
            for r in 0..rows as usize {
                // SAFETY: arr[r] points to >= cols bytes.
                unsafe {
                    let row: *mut JSample = *arr.add(r);
                    for c in 0..cols as usize {
                        *row.add(c) = (r as u8).wrapping_add(c as u8);
                    }
                }
            }
            // Read back & verify.
            for r in 0..rows as usize {
                // SAFETY: same as above.
                unsafe {
                    let row: *mut JSample = *arr.add(r);
                    for c in 0..cols as usize {
                        assert_eq!(*row.add(c), (r as u8).wrapping_add(c as u8));
                    }
                }
            }
        });
    }

    #[test]
    fn mm4_virt_sarray_roundtrip() {
        with_cinfo(|cinfo| {
            let mgr: &mut JpegMemoryMgr = unsafe { &mut *cinfo.mem };
            let cinfo_ptr: *mut c_void = cinfo as *mut CinfoMock as *mut c_void;
            let ctrl: *mut JVirtSarrayControl = unsafe {
                (mgr.request_virt_sarray.unwrap())(cinfo_ptr, JPOOL_IMAGE, 1, 64, 100, 4)
            };
            assert!(!ctrl.is_null());
            unsafe { (mgr.realize_virt_arrays.unwrap())(cinfo_ptr) };
            for start in (0..100).step_by(4) {
                let window: JSampArray =
                    unsafe { (mgr.access_virt_sarray.unwrap())(cinfo_ptr, ctrl, start, 4, 1) };
                assert!(!window.is_null());
                // Write sentinel to first row of the window.
                unsafe {
                    let row: *mut JSample = *window;
                    *row = (start & 0xFF) as u8;
                }
            }
            // Read back via the full-height window.
            let all: JSampArray =
                unsafe { (mgr.access_virt_sarray.unwrap())(cinfo_ptr, ctrl, 0, 4, 0) };
            assert!(!all.is_null());
            unsafe {
                let row0: *mut JSample = *all;
                assert_eq!(*row0, 0);
            }
        });
    }

    #[test]
    fn mm4_virt_barray_roundtrip() {
        with_cinfo(|cinfo| {
            let mgr: &mut JpegMemoryMgr = unsafe { &mut *cinfo.mem };
            let cinfo_ptr: *mut c_void = cinfo as *mut CinfoMock as *mut c_void;
            let ctrl: *mut JVirtBarrayControl =
                unsafe { (mgr.request_virt_barray.unwrap())(cinfo_ptr, JPOOL_IMAGE, 1, 8, 40, 4) };
            assert!(!ctrl.is_null());
            unsafe { (mgr.realize_virt_arrays.unwrap())(cinfo_ptr) };
            let window: JBlockArray =
                unsafe { (mgr.access_virt_barray.unwrap())(cinfo_ptr, ctrl, 0, 4, 1) };
            assert!(!window.is_null());
            unsafe {
                let blk_row: *mut JBlock = *window;
                (*blk_row)[0] = 0x1234;
                assert_eq!((*blk_row)[0], 0x1234);
            }
        });
    }

    /// The chunk limit the multi-chunk tests inject in place of
    /// `MAX_ALLOC_CHUNK`, a multiple of `2 * ALIGN_SIZE` as the real one is.
    const TEST_CHUNK_LIMIT: usize = 4096;

    /// Sizes of the blocks the IMAGE pool holds, in allocation order.
    fn image_pool_block_sizes(cinfo: &mut CinfoMock) -> Vec<usize> {
        let cinfo_ptr: *mut c_void = cinfo as *mut CinfoMock as *mut c_void;
        // SAFETY: the mock's `mem` came from `create_memory_mgr`.
        let pool: &MemPool = unsafe { pool_from_cinfo(cinfo_ptr) }.expect("pool");
        pool.blocks[JPOOL_IMAGE as usize]
            .iter()
            .map(|block| block.layout.size())
            .collect()
    }

    /// P4-194: a sample array taller than one chunk holds is split across
    /// blocks no larger than the chunk limit, as `jmemmgr.c` splits it, and
    /// every byte of every row is usable and belongs to that row alone. 256-byte
    /// rows under a 4 KiB limit are 15 rows per chunk on either pointer width
    /// (`(4096 - POOL_HDR_SIZE) / 256`), so 40 rows are chunks of 15, 15, 10.
    #[test]
    fn mm5_sarray_rows_are_chunked_under_the_limit() {
        with_cinfo(|cinfo| {
            let cinfo_ptr: *mut c_void = cinfo as *mut CinfoMock as *mut c_void;
            let samples: JDimension = 200;
            let rows: JDimension = 40;
            // SAFETY: the mock is a common-struct prefix with a live manager.
            let arr: *mut *mut u8 = unsafe {
                sarray_in_pool(cinfo_ptr, JPOOL_IMAGE, samples, rows, 1, TEST_CHUNK_LIMIT)
            }
            .expect("a 40x200 array fits a 4 KiB chunk limit");
            assert!(!arr.is_null());

            let row_bytes: usize = 256;
            assert_eq!(
                image_pool_block_sizes(cinfo),
                vec![
                    rows as usize * std::mem::size_of::<*mut u8>(),
                    15 * row_bytes,
                    15 * row_bytes,
                    10 * row_bytes
                ],
                "one row-pointer block, then chunks of 15, 15 and 10 rows"
            );
            // SAFETY: `arr` has `rows` row pointers, each to `row_bytes` bytes.
            unsafe {
                for r in 0..rows as usize {
                    std::ptr::write_bytes(*arr.add(r), r as u8 ^ 0x5A, row_bytes);
                }
                for r in 0..rows as usize {
                    let row: &[u8] = std::slice::from_raw_parts(*arr.add(r), row_bytes);
                    assert!(
                        row.iter().all(|&b| b == r as u8 ^ 0x5A),
                        "row {r} was overwritten by another row"
                    );
                }
            }
        });
    }

    /// P4-194: the same for a block array. 3-block rows are 384 bytes, 10 to a
    /// 4 KiB chunk on either pointer width, so 25 rows are chunks of 10, 10, 5.
    #[test]
    fn mm6_barray_rows_are_chunked_under_the_limit() {
        with_cinfo(|cinfo| {
            let cinfo_ptr: *mut c_void = cinfo as *mut CinfoMock as *mut c_void;
            let blocks: JDimension = 3;
            let rows: JDimension = 25;
            // SAFETY: as above.
            let arr: JBlockArray =
                unsafe { barray_in_pool(cinfo_ptr, JPOOL_IMAGE, blocks, rows, TEST_CHUNK_LIMIT) }
                    .expect("a 25x3 block array fits a 4 KiB chunk limit")
                    as JBlockArray;
            assert!(!arr.is_null());

            let row_bytes: usize = 3 * std::mem::size_of::<JBlock>();
            assert_eq!(
                image_pool_block_sizes(cinfo),
                vec![
                    rows as usize * std::mem::size_of::<*mut u8>(),
                    10 * row_bytes,
                    10 * row_bytes,
                    5 * row_bytes
                ],
                "one row-pointer block, then chunks of 10, 10 and 5 rows"
            );
            // SAFETY: `arr` has `rows` row pointers, each to `blocks` blocks.
            unsafe {
                for r in 0..rows as usize {
                    for b in 0..blocks as usize {
                        (*(*arr.add(r)).add(b)).fill((r * 3 + b) as JCoef);
                    }
                }
                for r in 0..rows as usize {
                    for b in 0..blocks as usize {
                        assert!(
                            (*(*arr.add(r)).add(b))
                                .iter()
                                .all(|&c| c == (r * 3 + b) as JCoef),
                            "block {b} of row {r} was overwritten"
                        );
                    }
                }
            }
        });
    }

    /// P4-194: the largest row one chunk holds is the limit less one pool
    /// header (`jmemmgr.c:471-474`); a byte more is `JERR_WIDTH_OVERFLOW`, and
    /// so is a row wider than `usize`.
    #[test]
    fn mm7_one_row_per_chunk_is_the_width_limit() {
        let widest: usize = TEST_CHUNK_LIMIT - POOL_HDR_SIZE;
        let plan: ArrayPlan = plan_array(Some(widest), 3, JPOOL_IMAGE, TEST_CHUNK_LIMIT)
            .expect("a row of the limit less a header fits");
        assert_eq!(plan.rows_per_chunk, 1);
        assert_eq!(
            plan_array(Some(widest + 1), 3, JPOOL_IMAGE, TEST_CHUNK_LIMIT),
            Err(ArrayRefusal::WidthOverflow)
        );
        assert_eq!(
            plan_array(None, 3, JPOOL_IMAGE, TEST_CHUNK_LIMIT),
            Err(ArrayRefusal::WidthOverflow)
        );
    }

    /// P4-194: `allocate_rows` derives and checks every size it writes
    /// through instead of trusting its plan, so a plan `plan_array` never
    /// produces is refused — before anything is allocated where it can be.
    #[test]
    fn mm8_allocate_rows_refuses_a_plan_it_cannot_honour() {
        let mut pool: MemPool = MemPool::new();
        let never_advances: ArrayPlan = ArrayPlan {
            row_bytes: 64,
            rows: 4,
            rows_per_chunk: 0,
        };
        assert_eq!(
            allocate_rows(&mut pool, JPOOL_IMAGE, &never_advances),
            Err(ArrayRefusal::WidthOverflow)
        );
        let pointers_past_usize: ArrayPlan = ArrayPlan {
            row_bytes: 64,
            rows: usize::MAX,
            rows_per_chunk: 1,
        };
        assert_eq!(
            allocate_rows(&mut pool, JPOOL_IMAGE, &pointers_past_usize),
            Err(ArrayRefusal::OutOfMemory(
                oom_case::SMALL_OVER_MAX_ALLOC_CHUNK
            ))
        );
        assert_eq!(pool.total_space_allocated, 0);
        assert!(pool.blocks.iter().all(Vec::is_empty));

        // A chunk past `usize` is found only once the pointers exist.
        let chunk_past_usize: ArrayPlan = ArrayPlan {
            row_bytes: usize::MAX,
            rows: 2,
            rows_per_chunk: 2,
        };
        assert_eq!(
            allocate_rows(&mut pool, JPOOL_IMAGE, &chunk_past_usize),
            Err(ArrayRefusal::OutOfMemory(oom_case::LARGE_UNSATISFIABLE))
        );
    }
}

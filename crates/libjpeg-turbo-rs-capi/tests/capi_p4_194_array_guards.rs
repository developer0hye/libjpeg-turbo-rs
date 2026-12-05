//! P4-194 (#613): the memory manager's `alloc_sarray` / `alloc_barray` vtable
//! slots must refuse a geometry they cannot allocate the way `jmemmgr.c` does
//! — through the caller's `error_exit`, with upstream's code — instead of
//! sizing the allocation with a product that wraps.
//!
//! Both slots take two `JDIMENSION` (`unsigned int`) arguments and used to size
//! one block as `row_bytes * rows` with plain `*`. On a 32-bit target the
//! products wrap inside the address space: a 12-bit row of `2^31 + 32` samples
//! is `2^32 + 64` bytes, which wrapped to a 64-byte row, and the slot returned
//! it. On a 64-bit target only arguments no frame produces overflowed it, such
//! as `(u32::MAX, u32::MAX)`. Upstream (`jmemmgr.c:435-543`, `:552-595`) never
//! forms those products:
//!
//! * a sample row wider than `MAX_ALLOC_CHUNK` (1e9) samples is
//!   `out_of_memory(cinfo, 9)` — `JERR_OUT_OF_MEMORY` with case 9 (`:462-466`);
//! * a row that does not fit one `MAX_ALLOC_CHUNK` allocation next to its
//!   pool header is `JERR_WIDTH_OVERFLOW` (`:471-474`, `:567-570`);
//! * the row-pointer array is an `alloc_small` request, so one over
//!   `MAX_ALLOC_CHUNK` bytes is case 7 (`:281-285`), and one whose header and
//!   alignment slack push it over is case 1 (`:289-291`);
//! * a pool id other than `JPOOL_PERMANENT` / `JPOOL_IMAGE` is
//!   `JERR_BAD_POOL_ID` with the id (`:294-295`);
//! * every other row is allocated in chunks of at most `MAX_ALLOC_CHUNK`
//!   bytes, so the total is never one product;
//! * `realize_virt_arrays` allocates each virtual array the same way
//!   (`:782-783`, `:806-807`), so it raises the same codes.
//!
//! Every refused pair below is refused before anything is allocated, and the
//! arrays that are allocated are small, so the suite runs on the 32-bit ARMv7
//! leg (`armv7.yml`) as well as on 64-bit hosts, with the same expected
//! codes. The codes are pinned from `jmemmgr.c`;
//! `capi_p4_194_array_guards_c_parity.rs` compares them with stock libjpeg's.
//!
//! `support/array_slot.rs` makes each call and records the raise; it also
//! asserts that a slot which raised returned NULL rather than carrying on.

use std::ffi::c_int;

#[path = "support/array_slot.rs"]
mod array_slot;

use array_slot::{call_both, Outcome, Slot, PARM_SENTINEL};
use libjpeg_turbo_rs_capi::memmgr::{JPOOL_IMAGE, JPOOL_PERMANENT};

/// `jerror.h` at v8: "Invalid memory pool code %d".
const JERR_BAD_POOL_ID: c_int = 15;
/// `jerror.h` at v8: "Insufficient memory (case %d)".
const JERR_OUT_OF_MEMORY: c_int = 56;
/// `jerror.h` at v8: "Image too wide for this implementation".
const JERR_WIDTH_OVERFLOW: c_int = 72;
/// `jmemsys.h:62`.
const MAX_ALLOC_CHUNK: u32 = 1_000_000_000;
/// `jmemmgr.c:281-285`: `alloc_small` asked for more than `MAX_ALLOC_CHUNK`.
const OOM_SMALL_OVER_MAX_ALLOC_CHUNK: c_int = 7;
/// `jmemmgr.c:289-291`: `alloc_small`'s request plus its pool header and
/// alignment slack exceeds `MAX_ALLOC_CHUNK`.
const OOM_SMALL_UNSATISFIABLE: c_int = 1;
/// `jmemmgr.c:462-466`: `alloc_sarray` asked for more than `MAX_ALLOC_CHUNK`
/// samples per row.
const OOM_SARRAY_TOO_WIDE: c_int = 9;

fn oom(case: c_int) -> Outcome {
    Outcome::Raised {
        code: JERR_OUT_OF_MEMORY,
        parm: case,
    }
}

/// `JERR_WIDTH_OVERFLOW` is an `ERREXIT` without a parameter, so
/// `msg_parm` keeps what the caller left there.
fn width_overflow() -> Outcome {
    Outcome::Raised {
        code: JERR_WIDTH_OVERFLOW,
        parm: PARM_SENTINEL,
    }
}

/// Issue #613: the acceptance criterion's pair. `u32::MAX` samples by
/// `u32::MAX` rows is a product no `usize` holds; upstream refuses the width
/// before it forms any product.
#[test]
fn sarray_with_a_product_no_usize_holds_raises_out_of_memory_case_9() {
    for precision in [8, 12, 16] {
        assert_eq!(
            call_both(precision, Slot::Sarray, JPOOL_IMAGE, u32::MAX, u32::MAX),
            oom(OOM_SARRAY_TOO_WIDE),
            "alloc_sarray(u32::MAX, u32::MAX) at {precision}-bit"
        );
    }
}

/// Issue #613: the 32-bit wrap itself. At 12 bits a row of `2^31 + 32`
/// samples is `2^32 + 64` bytes, which a 32-bit `usize` wrapped to 64, and
/// the slot returned 64-byte rows. One sample past `MAX_ALLOC_CHUNK` is the
/// boundary.
#[test]
fn sarray_wider_than_max_alloc_chunk_samples_raises_out_of_memory_case_9() {
    for (precision, width) in [
        (12, (1u32 << 31) + 32),
        (8, MAX_ALLOC_CHUNK + 1),
        (12, MAX_ALLOC_CHUNK + 1),
    ] {
        assert_eq!(
            call_both(precision, Slot::Sarray, JPOOL_IMAGE, width, 1),
            oom(OOM_SARRAY_TOO_WIDE),
            "alloc_sarray({width}, 1) at {precision}-bit"
        );
    }
}

/// Issue #613: a row of at most `MAX_ALLOC_CHUNK` samples that still cannot
/// share one `MAX_ALLOC_CHUNK` allocation with its pool header is
/// `JERR_WIDTH_OVERFLOW`. Exactly `MAX_ALLOC_CHUNK` one-byte samples is the
/// 8-bit boundary; at 12 bits, half of it already is.
#[test]
fn sarray_row_that_cannot_fit_one_chunk_raises_width_overflow() {
    for (precision, width) in [
        (8, MAX_ALLOC_CHUNK),
        (12, MAX_ALLOC_CHUNK / 2),
        (16, MAX_ALLOC_CHUNK / 2),
        (12, MAX_ALLOC_CHUNK),
    ] {
        assert_eq!(
            call_both(precision, Slot::Sarray, JPOOL_IMAGE, width, 1),
            width_overflow(),
            "alloc_sarray({width}, 1) at {precision}-bit"
        );
    }
}

/// Issue #613: the acceptance criterion's pair on the block slot, which has no
/// sample-width guard: `u32::MAX` 128-byte blocks per row is wider than any
/// allocation, and on a 32-bit target wider than `usize`.
#[test]
fn barray_with_a_product_no_usize_holds_raises_width_overflow() {
    assert_eq!(
        call_both(8, Slot::Barray, JPOOL_IMAGE, u32::MAX, u32::MAX),
        width_overflow()
    );
}

/// Issue #613: `2^25 + 1` blocks is `2^32 + 128` bytes, which a 32-bit
/// `usize` wrapped to one block. 7,812,500 blocks is exactly `MAX_ALLOC_CHUNK`
/// bytes, the smallest row that does not fit beside its pool header.
#[test]
fn barray_row_that_cannot_fit_one_chunk_raises_width_overflow() {
    for blocks in [(1u32 << 25) + 1, MAX_ALLOC_CHUNK / 128] {
        assert_eq!(
            call_both(8, Slot::Barray, JPOOL_IMAGE, blocks, 1),
            width_overflow(),
            "alloc_barray({blocks}, 1)"
        );
    }
}

/// Issue #613: a narrow row with `u32::MAX` rows. The row-pointer array is
/// `u32::MAX` pointers — more than `MAX_ALLOC_CHUNK` bytes, and more than a
/// 32-bit `usize` holds — which `alloc_small` refuses as case 7.
#[test]
fn row_pointer_array_over_max_alloc_chunk_raises_out_of_memory_case_7() {
    for slot in [Slot::Sarray, Slot::Barray] {
        assert_eq!(
            call_both(8, slot, JPOOL_IMAGE, 1, u32::MAX),
            oom(OOM_SMALL_OVER_MAX_ALLOC_CHUNK),
            "{slot:?}(1, u32::MAX)"
        );
    }
}

/// Issue #613: a row-pointer array of exactly `MAX_ALLOC_CHUNK` bytes passes
/// `alloc_small`'s first check and fails its second, once the pool header
/// and alignment slack are added: case 1.
#[test]
fn row_pointer_array_of_exactly_max_alloc_chunk_raises_out_of_memory_case_1() {
    let rows: u32 = MAX_ALLOC_CHUNK / std::mem::size_of::<*mut u8>() as u32;
    for slot in [Slot::Sarray, Slot::Barray] {
        assert_eq!(
            call_both(8, slot, JPOOL_IMAGE, 1, rows),
            oom(OOM_SMALL_UNSATISFIABLE),
            "{slot:?}(1, {rows})"
        );
    }
}

/// A pool id libjpeg does not define is `JERR_BAD_POOL_ID` with the id, not a
/// NULL the caller would dereference.
#[test]
fn unknown_pool_id_raises_bad_pool_id() {
    for pool_id in [2, -1] {
        for slot in [Slot::Sarray, Slot::Barray] {
            assert_eq!(
                call_both(8, slot, pool_id, 16, 16),
                Outcome::Raised {
                    code: JERR_BAD_POOL_ID,
                    parm: pool_id
                },
                "{slot:?} in pool {pool_id}"
            );
        }
    }
}

/// Issue #613: `realize_virt_arrays` sizes a virtual array the way
/// `alloc_sarray` / `alloc_barray` do, so one whose single row cannot share a
/// chunk with its pool header raises `JERR_WIDTH_OVERFLOW` from inside
/// `realize`, as upstream's does, instead of leaving the array unrealized.
/// Neither total trips the budget pre-pass, which under the default
/// `max_memory_to_use` (0, unlimited) admits any total a `usize` holds.
#[test]
fn realized_virtual_array_too_wide_for_one_chunk_raises_width_overflow() {
    for (slot, width) in [
        (Slot::VirtSarray, MAX_ALLOC_CHUNK),
        (Slot::VirtBarray, MAX_ALLOC_CHUNK / 128),
    ] {
        assert_eq!(
            call_both(8, slot, JPOOL_IMAGE, width, 1),
            width_overflow(),
            "{slot:?}({width}, 1)"
        );
    }
}

/// The guards refuse only what upstream refuses: ordinary arrays in either
/// pool still come back without a raise, and ordinary virtual arrays are
/// realized without one.
#[test]
fn ordinary_arrays_are_still_allocated() {
    for pool_id in [JPOOL_PERMANENT, JPOOL_IMAGE] {
        for slot in [Slot::Sarray, Slot::Barray] {
            for precision in [8, 12] {
                assert_eq!(
                    call_both(precision, slot, pool_id, 640 * 3, 16),
                    Outcome::Returned { is_null: false },
                    "{slot:?}(1920, 16) in pool {pool_id} at {precision}-bit"
                );
            }
        }
    }
    for (slot, width, rows) in [(Slot::VirtSarray, 640 * 3, 16), (Slot::VirtBarray, 3, 25)] {
        assert_eq!(
            call_both(8, slot, JPOOL_IMAGE, width, rows),
            Outcome::Returned { is_null: false },
            "{slot:?}({width}, {rows})"
        );
    }
}

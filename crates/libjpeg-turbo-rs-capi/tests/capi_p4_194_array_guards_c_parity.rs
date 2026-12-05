//! P4-194 (#613): the shim's `alloc_sarray` / `alloc_barray` refuse each
//! geometry `capi_p4_194_array_guards.rs` pins with the code and parameter
//! stock libjpeg's memory manager raises for it.
//!
//! `examples/memmgr_array_guard_oracle.c` makes the same call on stock
//! libjpeg, linked statically where the install has an archive, and prints
//! what its `error_exit` saw. Every refused case here is refused by stock
//! before it allocates anything; three small arrays calibrate the "returned"
//! side.
//!
//! The oracle needs a stock *v8* libjpeg development install
//! (`helpers::build_classic_oracle`); without one the suite prints SKIP,
//! unless `LIBJPEG_TURBO_PREFIX` says one is provisioned, which makes it a
//! failure. Cases above 8 bits need libjpeg-turbo 3.0 or later, whose
//! `alloc_sarray` sizes 12- and 16-bit samples as two bytes.
//!
//! 64-bit hosts only: on a 32-bit target upstream's own `numrows *
//! sizeof(JSAMPROW)` and `(long)blocksperrow * sizeof(JBLOCK)` wrap, so stock
//! has no answer to compare with there; `capi_p4_194_array_guards.rs` runs the
//! shim's refusals on the ARMv7 leg against the codes read from `jmemmgr.c`.
#![cfg(target_pointer_width = "64")]

use std::ffi::c_int;
use std::path::{Path, PathBuf};
use std::process::Command;

#[path = "support/array_slot.rs"]
mod array_slot;
mod helpers;

use array_slot::{call, Kind, Outcome, Slot};
use libjpeg_turbo_rs_capi::memmgr::JPOOL_IMAGE;

/// The oracle's exit status for "this libjpeg predates libjpeg-turbo 3.0".
const ORACLE_NEEDS_3_0: i32 = 3;
/// `jmemsys.h:62`.
const MAX_ALLOC_CHUNK: u32 = 1_000_000_000;

/// One request, made identically on stock and on the shim.
struct Case {
    slot: Slot,
    precision: c_int,
    pool_id: c_int,
    width: u32,
    rows: u32,
}

const fn case(slot: Slot, precision: c_int, pool_id: c_int, width: u32, rows: u32) -> Case {
    Case {
        slot,
        precision,
        pool_id,
        width,
        rows,
    }
}

/// Every refused geometry `capi_p4_194_array_guards.rs` pins, plus three small
/// arrays both must allocate.
const CASES: [Case; 26] = [
    // out_of_memory(cinfo, 9): more than MAX_ALLOC_CHUNK samples per row.
    case(Slot::Sarray, 8, JPOOL_IMAGE, u32::MAX, u32::MAX),
    case(Slot::Sarray, 12, JPOOL_IMAGE, u32::MAX, u32::MAX),
    case(Slot::Sarray, 16, JPOOL_IMAGE, u32::MAX, u32::MAX),
    case(Slot::Sarray, 12, JPOOL_IMAGE, (1 << 31) + 32, 1),
    case(Slot::Sarray, 8, JPOOL_IMAGE, MAX_ALLOC_CHUNK + 1, 1),
    case(Slot::Sarray, 12, JPOOL_IMAGE, MAX_ALLOC_CHUNK + 1, 1),
    // JERR_WIDTH_OVERFLOW: one row does not fit one chunk beside its header.
    case(Slot::Sarray, 8, JPOOL_IMAGE, MAX_ALLOC_CHUNK, 1),
    case(Slot::Sarray, 12, JPOOL_IMAGE, MAX_ALLOC_CHUNK / 2, 1),
    case(Slot::Sarray, 16, JPOOL_IMAGE, MAX_ALLOC_CHUNK / 2, 1),
    case(Slot::Sarray, 12, JPOOL_IMAGE, MAX_ALLOC_CHUNK, 1),
    case(Slot::Barray, 8, JPOOL_IMAGE, u32::MAX, u32::MAX),
    case(Slot::Barray, 8, JPOOL_IMAGE, (1 << 25) + 1, 1),
    case(Slot::Barray, 8, JPOOL_IMAGE, MAX_ALLOC_CHUNK / 128, 1),
    // out_of_memory(cinfo, 7) and (cinfo, 1): the row-pointer array.
    case(Slot::Sarray, 8, JPOOL_IMAGE, 1, u32::MAX),
    case(Slot::Barray, 8, JPOOL_IMAGE, 1, u32::MAX),
    case(Slot::Sarray, 8, JPOOL_IMAGE, 1, MAX_ALLOC_CHUNK / 8),
    case(Slot::Barray, 8, JPOOL_IMAGE, 1, MAX_ALLOC_CHUNK / 8),
    // JERR_BAD_POOL_ID with the id.
    case(Slot::Sarray, 8, 2, 16, 16),
    case(Slot::Sarray, 8, -1, 16, 16),
    case(Slot::Barray, 8, 2, 16, 16),
    case(Slot::Barray, 8, -1, 16, 16),
    // JERR_WIDTH_OVERFLOW from inside realize_virt_arrays.
    case(Slot::VirtSarray, 8, JPOOL_IMAGE, MAX_ALLOC_CHUNK, 1),
    case(Slot::VirtBarray, 8, JPOOL_IMAGE, MAX_ALLOC_CHUNK / 128, 1),
    // Allocated, or realized, by both.
    case(Slot::Sarray, 12, JPOOL_IMAGE, 1920, 16),
    case(Slot::VirtSarray, 8, JPOOL_IMAGE, 1920, 16),
    case(Slot::VirtBarray, 8, JPOOL_IMAGE, 3, 25),
];

/// Build the oracle; the one test that uses it calls this once.
fn oracle() -> Option<PathBuf> {
    let oracle: Option<PathBuf> = helpers::build_classic_oracle("memmgr_array_guard_oracle");
    if oracle.is_none() {
        eprintln!(
            "SKIP: no classic libjpeg development install found; set LIBJPEG_TURBO_PREFIX to make \
             this a hard failure."
        );
    }
    oracle
}

/// Stock's outcome for `case` on an object of `kind`, or `None` when this
/// libjpeg cannot run it (a precision above 8 before libjpeg-turbo 3.0).
fn run_stock(oracle: &Path, kind: Kind, case: &Case) -> Option<Outcome> {
    let output = Command::new(oracle)
        .arg(match kind {
            Kind::Decompress => "decompress",
            Kind::Compress => "compress",
        })
        .arg(case.precision.to_string())
        .arg(match case.slot {
            Slot::Sarray => "sarray",
            Slot::Barray => "barray",
            Slot::VirtSarray => "virt_sarray",
            Slot::VirtBarray => "virt_barray",
        })
        .arg(case.pool_id.to_string())
        .arg(case.width.to_string())
        .arg(case.rows.to_string())
        .output()
        .unwrap_or_else(|e| panic!("failed to run {}: {e}", oracle.display()));
    if output.status.code() == Some(ORACLE_NEEDS_3_0) {
        assert!(
            !helpers::oracle_is_required(),
            "the provisioned libjpeg predates libjpeg-turbo 3.0 and cannot size {}-bit rows",
            case.precision
        );
        eprintln!(
            "SKIP ({:?}({}, {}) at {}-bit): the stock libjpeg found predates libjpeg-turbo 3.0",
            case.slot, case.width, case.rows, case.precision
        );
        return None;
    }
    assert!(
        output.status.success(),
        "memmgr_array_guard_oracle exited {:?}:\n{}",
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout: String = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let fields: Vec<&str> = stdout.split_whitespace().collect();
    Some(match fields.as_slice() {
        ["RAISED", code, parm] => Outcome::Raised {
            code: code.parse().expect("oracle msg_code"),
            parm: parm.parse().expect("oracle msg_parm"),
        },
        ["RETURNED", "NULL"] => Outcome::Returned { is_null: true },
        ["RETURNED", "NONNULL"] => Outcome::Returned { is_null: false },
        _ => panic!("unexpected oracle output: {stdout:?}"),
    })
}

/// Issue #613: for every pinned geometry, on both kinds of object, the shim's
/// `error_exit` sees what stock's does.
#[test]
fn array_slot_refusals_match_stock_libjpeg() {
    let Some(oracle) = oracle() else {
        return;
    };
    let mut compared: usize = 0;
    for case in &CASES {
        for kind in [Kind::Decompress, Kind::Compress] {
            let Some(stock) = run_stock(&oracle, kind, case) else {
                continue;
            };
            let ours: Outcome = call(
                kind,
                case.precision,
                case.slot,
                case.pool_id,
                case.width,
                case.rows,
            );
            assert_eq!(
                ours, stock,
                "{kind:?} {:?}({}, {}) in pool {} at {}-bit: the shim (left) and stock libjpeg \
                 (right) disagree",
                case.slot, case.width, case.rows, case.pool_id, case.precision
            );
            compared += 1;
        }
    }
    assert!(compared > 0, "no case was compared with stock");
    eprintln!("compared {compared} calls with stock libjpeg");
}

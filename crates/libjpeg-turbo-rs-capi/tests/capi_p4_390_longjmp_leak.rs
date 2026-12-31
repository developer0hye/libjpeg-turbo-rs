//! P4-390: a call that ends in `longjmp` leaves nothing in the heap.
//!
//! An application's `error_exit` usually leaves that way, and so may the functions
//! of its source or destination. What the library holds at that moment is lost.
//! `jpeg_start_decompress` held a copy of the whole datastream when it raised, so a
//! program that was given cut-off photographs lost as much memory as each of them
//! was long.
#![cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]

#[path = "support/cdylib.rs"]
mod cdylib;
mod helpers;

/// The tables without a picture, the pictures without tables, those that a raising
/// source cuts off and the files that find no room. They fail in every library.
const LEAST_FAILURES: usize = 10 * (32 + 32 + 120 + 36);

/// Asserts that no case left anything, and that calls did fail.
fn assert_no_leak(library: &str, output: &str) {
    let (leaks, summary): (Vec<&str>, Vec<&str>) = output
        .lines()
        .partition(|line: &&str| line.starts_with("LEAK"));
    assert!(leaks.is_empty(), "{library}:\n{}", leaks.join("\n"));
    println!("{library}: {}", summary.join("\n"));
    let failed: usize = summary[0]
        .split(' ')
        .nth(2)
        .and_then(|calls: &str| calls.parse().ok())
        .expect("`N cases, M of L calls failed`");
    assert!(failed >= LEAST_FAILURES, "{library}: {}", summary[0]);
}

#[test]
fn a_call_that_ends_in_longjmp_leaves_nothing_in_the_heap() {
    // These keep small blocks back, and count them as in use.
    std::env::set_var("MallocNanoZone", "0");
    // The others overwrite what is freed.
    std::env::set_var("MallocScribble", "1");
    std::env::set_var(
        "GLIBC_TUNABLES",
        "glibc.malloc.tcache_count=0:glibc.malloc.perturb=165",
    );
    let Some(stock) = helpers::build_classic_oracle("longjmp_leak_oracle") else {
        eprintln!(
            "SKIP: no stock v8 libjpeg development install found; the C program for P4-390 \
             cannot be built. Set LIBJPEG_TURBO_PREFIX to make this a hard failure."
        );
        return;
    };
    let include_dirs: Vec<std::path::PathBuf> = helpers::find_libjpeg_dev()
        .expect("the install that built the oracle")
        .include_dirs;
    let ours: std::path::PathBuf =
        helpers::build_against_shim("longjmp_leak_oracle", &cdylib::cdylib_path(), &include_dirs);
    assert_no_leak("stock", &helpers::run_oracle(&stock, &[]));
    assert_no_leak("this library", &helpers::run_against_shim(&ours, &[]));
    // No destination may abort the compressor and go on. This one does, and it gets the
    // whole file, as with capi 0.3.2.
    assert_eq!(
        helpers::run_against_shim(&ours, &["abort"]),
        "the same file\n"
    );
}

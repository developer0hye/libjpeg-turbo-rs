//! P4-362: a `jpeg_compress_struct` that wrote a lossless image returns to
//! lossy compression with the next `jpeg_set_defaults`.
//!
//! One compressor can write a series of images. Its settings last until
//! `jpeg_set_defaults` takes them back. This crate keeps the lossless mode
//! beside the public struct, and `jpeg_set_defaults` did not reach it.
//!
//! `examples/compressor_reuse_oracle.c` writes two images with one compressor,
//! with stock libjpeg-turbo and with this crate's library.
#![cfg(unix)]

use std::path::PathBuf;

mod helpers;

#[path = "support/cdylib.rs"]
mod cdylib;

/// Compare the second images that follow each of the oracle's `leftovers`.
fn assert_second_images_match_stock(leftovers: &str, trials: usize) {
    let Some(stock) = helpers::build_classic_oracle("compressor_reuse_oracle") else {
        eprintln!(
            "SKIP: no stock v8 libjpeg development install found; the C oracle \
             for P4-362 cannot be built. Set LIBJPEG_TURBO_PREFIX to make this \
             a hard failure."
        );
        return;
    };
    let include_dirs: Vec<PathBuf> = helpers::find_libjpeg_dev()
        .expect("the install that built the oracle")
        .include_dirs;
    let ours: PathBuf = helpers::build_against_shim(
        "compressor_reuse_oracle",
        &cdylib::cdylib_path(),
        &include_dirs,
    );
    let stock: String = helpers::run_oracle(&stock, &[leftovers]);
    let ours: String = helpers::run_against_shim(&ours, &[leftovers]);
    assert_eq!(stock.lines().count(), trials);
    assert_eq!(ours.lines().count(), trials);
    assert!(!stock.contains("error"), "stock refused a trial:\n{stock}");
    let different: Vec<String> = stock
        .lines()
        .zip(ours.lines())
        .filter(|(stock, ours)| stock != ours)
        .map(|(stock, ours)| format!("stock: {stock}\nours:  {ours}"))
        .collect();
    assert!(
        different.is_empty(),
        "{} of {trials} second images differ, for example\n{}",
        different.len(),
        different[..different.len().min(8)].join("\n")
    );
}

/// 22 settings and none, on images that are finished, aborted, and reset with
/// `jpeg_abort`.
#[test]
fn the_settings_of_one_image_leave_with_jpeg_set_defaults() {
    assert_second_images_match_stock("settings", 219);
}

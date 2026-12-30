//! P4-379: `jpeg_read_header` raises for data that has no JPEG header.
//!
//! It returned `JPEG_SUSPENDED`, which asks the application for more data. A
//! program that gave it a PNG file, as `djpeg` may, went on with an object
//! without a picture, and one that waits for more waited forever.
//!
//! A file that is cut off behind its first SOS has a header. A program may give
//! what it has of a file to `jpeg_mem_src` again and again until it knows the
//! size of the picture.
//!
//! P4-385: if what a source has delivered ends with an EOI, that may be the one of
//! an Exif thumbnail. The source `bytes` delivers one byte at a time.
#![cfg(unix)]

#[path = "support/cdylib.rs"]
mod cdylib;
mod helpers;

/// `source data size: outcome`.
fn split(line: &str) -> (&str, &str) {
    line.split_once(": ").expect("`case: outcome`")
}

#[test]
fn the_outcomes_are_those_of_stock_libjpeg() {
    let Some(stock) = helpers::build_classic_oracle("unreadable_header_oracle") else {
        eprintln!(
            "SKIP: no stock v8 libjpeg development install found; the C oracle for P4-379 \
             cannot be built. Set LIBJPEG_TURBO_PREFIX to make this a hard failure."
        );
        return;
    };
    let include_dirs: Vec<std::path::PathBuf> = helpers::find_libjpeg_dev()
        .expect("the install that built the oracle")
        .include_dirs;
    let ours: std::path::PathBuf = helpers::build_against_shim(
        "unreadable_header_oracle",
        &cdylib::cdylib_path(),
        &include_dirs,
    );
    let files: tempfile::TempDir = tempfile::tempdir().expect("tempdir");
    let folder: &str = files.path().to_str().expect("a UTF-8 path");
    let stock: String = helpers::run_oracle(&stock, &[folder, "write"]);
    let ours: String = helpers::run_against_shim(&ours, &[folder]);
    assert_eq!(stock.lines().count(), ours.lines().count());
    let (mut equal, mut other_code, mut cut_scan_header): (usize, usize, usize) = (0, 0, 0);
    for (stock, ours) in stock.lines().zip(ours.lines()) {
        let ((case, expected), (same_case, got)) = (split(stock), split(ours));
        assert_eq!(case, same_case);
        if got == expected {
            equal += 1;
            continue;
        }
        // Behind a sound start upstream says more exactly what is wrong. If
        // only the last bytes of the SOS segment are missing, it takes those of
        // the EOI that it puts behind the data.
        let sound_start: bool = [" soi", " jpeg", " three-scans", " progressive"]
            .iter()
            .any(|data| case.contains(data));
        assert!(
            sound_start && ["error 12", "error 53"].contains(&got),
            "{case}: stock {expected}, ours {got}"
        );
        if expected.starts_with("returned 1") {
            cut_scan_header += 1;
        } else {
            assert!(expected.starts_with("error "), "{case}: stock {expected}");
            other_code += 1;
        }
    }
    println!("{equal} outcomes as in stock, {other_code} errors with another code");
    // Of each of the six files four from memory, four from a stream and two byte
    // by byte.
    assert_eq!(cut_scan_header, 60, "{ours}");
}

//! P4-160: a program that leaves errors to the library ends as with stock.
//!
//! `error_exit` of `jerror.c` prints the text of the error and calls
//! `exit(EXIT_FAILURE)`. This library printed the number of the error and
//! aborted, so `djpeg` and `jpegtran` looked as if they had crashed, and what
//! they had buffered for stdout was lost.

use std::process::{Command, Output, Stdio};

use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg_CreateDecompress, jpeg_std_error, JpegDecompressPublic, JpegErrorMgr,
};

#[path = "support/cdylib.rs"]
#[cfg(unix)]
mod cdylib;
#[cfg(unix)]
mod helpers;

/// Runs on every platform: this test program starts itself again and makes an
/// error there.
#[test]
fn the_message_is_printed_and_the_exit_status_is_1() {
    const CHILD: &str = "LIBJPEG_TURBO_RS_DEFAULT_ERROR_EXIT_CHILD";
    if std::env::var_os(CHILD).is_some() {
        // SAFETY: a C caller's sequence with zeroed C structs. The call does
        // not come back.
        unsafe {
            let mut err: Box<JpegErrorMgr> = Box::new(std::mem::zeroed());
            let mut cinfo: Box<JpegDecompressPublic> = Box::new(std::mem::zeroed());
            jpeg_std_error(&mut *err);
            cinfo.err = &mut *err;
            let size: usize = std::mem::size_of::<JpegDecompressPublic>();
            jpeg_CreateDecompress((&raw mut *cinfo).cast(), 70, size);
        }
        std::process::exit(0);
    }
    let test: &str = "the_message_is_printed_and_the_exit_status_is_1";
    let child: Output = Command::new(std::env::current_exe().expect("this test program"))
        .args(["--exact", test, "--nocapture"])
        .env(CHILD, "1")
        .stdout(Stdio::null())
        .output()
        .expect("run this test program again");
    let printed: String = String::from_utf8_lossy(&child.stderr).into_owned();
    assert_eq!(child.status.code(), Some(1), "{}: {printed}", child.status);
    let message: &str = "Wrong JPEG library version: library is 80, caller expects 70\n";
    assert_eq!(printed, message);
}

#[cfg(unix)]
#[test]
fn a_c_program_ends_as_with_stock_libjpeg() {
    let Some(stock) = helpers::build_classic_oracle("default_error_exit_oracle") else {
        eprintln!(
            "SKIP: no stock v8 libjpeg development install found; the C oracle for P4-160 \
             cannot be built. Set LIBJPEG_TURBO_PREFIX to make this a hard failure."
        );
        return;
    };
    let include_dirs: Vec<std::path::PathBuf> = helpers::find_libjpeg_dev()
        .expect("the install that built the oracle")
        .include_dirs;
    let ours: std::path::PathBuf = helpers::build_against_shim(
        "default_error_exit_oracle",
        &cdylib::cdylib_path(),
        &include_dirs,
    );
    let library: &std::path::Path = ours.parent().expect("the folder of the program");
    for case in [
        "version",
        "size of the object",
        "no picture",
        "another format",
        "state",
        "colour space",
        "sampling factors",
        "own output",
        "own text",
    ] {
        let expected: Output = Command::new(&stock).arg(case).output().expect("stock");
        assert_eq!(expected.status.code(), Some(1), "{case}: {expected:?}");
        let got: Output = Command::new(&ours)
            .arg(case)
            .env("LD_LIBRARY_PATH", library)
            .env("DYLD_LIBRARY_PATH", library)
            .output()
            .expect("the shim");
        assert_eq!(got.status, expected.status, "{case}: {got:?}");
        for (name, got, expected) in [
            ("stdout", &got.stdout, &expected.stdout),
            ("stderr", &got.stderr, &expected.stderr),
        ] {
            let [got, expected] = [got, expected].map(|text| String::from_utf8_lossy(text));
            assert_eq!(got, expected, "{case}: {name}");
        }
    }
}

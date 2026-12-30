//! P4-277: C refuses a scan whose DC table has a symbol above 15 (16 in a
//! lossless frame), whether the scan uses the symbol or not
//! (`jpeg_make_d_derived_tbl`, jdhuff.c:248-260). Every decode path here has to
//! do as `djpeg` does with files made by `cjpeg` and given one more DC code.

mod helpers;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use helpers::TempFile;
use libjpeg_turbo_rs::{precision, raw_data_12, Decoder, ProgressiveDecoder, ScalingFactor};

type Decode = fn(&[u8]) -> libjpeg_turbo_rs::Result<()>;

fn with(data: &[u8], set: impl Fn(&mut Decoder<'_>)) -> libjpeg_turbo_rs::Result<()> {
    let mut decoder = Decoder::new(data)?;
    set(&mut decoder);
    decoder.decode_image().map(drop)
}

fn strips(data: &[u8]) -> libjpeg_turbo_rs::Result<()> {
    let mut reader = Decoder::new(data)?.into_raw_strips()?;
    while reader.next_strip()?.is_some() {}
    Ok(())
}

fn half_size(data: &[u8]) -> libjpeg_turbo_rs::Result<()> {
    let half = ScalingFactor::try_new(1, 2)?;
    with(data, |decoder| decoder.set_scale(half))
}

/// The ways to decode every 8-bit file with blocks.
const WAYS: [(&str, Decode); 6] = [
    ("strict", |data| with(data, |_| {})),
    ("lenient", |data| with(data, |d| d.set_lenient(true))),
    ("half size", half_size),
    ("planes", |data| Decoder::new(data)?.decode_raw().map(drop)),
    ("strips", strips),
    ("a reader", |data| {
        libjpeg_turbo_rs::decompress_from_reader_incremental(data).map(drop)
    }),
];

const COEFFICIENTS: (&str, Decode) = ("coefficients", |data| {
    libjpeg_turbo_rs::read_coefficients(data).map(drop)
});

/// Only for 4:2:0 and 4:4:4 in one scan
const ROWS: (&str, Decode) = ("rows", |data| {
    libjpeg_turbo_rs::for_each_rgb_row(data, |_| Ok(()))
});

fn all_scans(data: &[u8]) -> libjpeg_turbo_rs::Result<()> {
    let mut decoder = ProgressiveDecoder::new(data)?;
    while decoder.consume_input()? {}
    decoder.output().map(drop)
}

fn cjpeg(tool: &Path, picture: &Path, args: &[&str]) -> Vec<u8> {
    let output: Output = Command::new(tool)
        .args(args)
        .arg(picture)
        .output()
        .expect("run cjpeg");
    assert!(output.status.success(), "cjpeg {args:?}");
    output.stdout
}

/// Whether `djpeg` decodes the file. A refusal has to be the one for the table.
fn c_accepts(djpeg: &Path, jpeg: &[u8], what: &str) -> bool {
    let input = TempFile::new("p4_277.jpg");
    input.write_bytes(jpeg);
    let result: Output = Command::new(djpeg)
        .arg(input.path())
        .output()
        .expect("run djpeg");
    if !result.status.success() {
        let message = String::from_utf8_lossy(&result.stderr).into_owned();
        assert!(
            message.contains("Bogus Huffman table definition"),
            "{what}: {message}"
        );
    }
    result.status.success()
}

/// Positions of the marker codes in front of the scans' data and between them.
fn markers(jpeg: &[u8]) -> Vec<usize> {
    let mut found: Vec<usize> = Vec::new();
    let mut at: usize = 2;
    while at + 4 <= jpeg.len() {
        assert_eq!(jpeg[at], 0xFF);
        found.push(at + 1);
        at += 2 + usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
        if jpeg[*found.last().unwrap()] == 0xDA {
            while jpeg[at] != 0xFF || matches!(jpeg[at + 1], 0 | 0xD0..=0xD7) {
                at += 1;
            }
        }
    }
    found
}

/// The file with a code of 16 bits for `symbol` at the end of each DC table.
/// No block uses it, so the picture stays as it is.
fn with_dc_symbol(jpeg: &[u8], symbol: u8) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    let mut copied: usize = 0;
    for at in markers(jpeg) {
        // One table a segment, as `cjpeg` writes them.
        if jpeg[at] == 0xC4 && jpeg[at + 3] >> 4 == 0 {
            let length: usize = usize::from(u16::from_be_bytes([jpeg[at + 1], jpeg[at + 2]]));
            out.extend(&jpeg[copied..at + 1]);
            out.extend((length as u16 + 1).to_be_bytes());
            out.extend(&jpeg[at + 3..at + 19]);
            out.push(jpeg[at + 19] + 1); // codes of 16 bits
            out.extend(&jpeg[at + 20..at + 1 + length]);
            out.push(symbol);
            copied = at + 1 + length;
        }
    }
    assert!(copied > 0, "no DC table");
    out.extend(&jpeg[copied..]);
    out
}

fn check(djpeg: &Path, kind: &str, jpeg: &[u8], largest: u8, ways: &[(&str, Decode)]) {
    for symbol in [15, 16, 17, 32, 64, 85, 255] {
        let file: Vec<u8> = with_dc_symbol(jpeg, symbol);
        let what: String = format!("{kind}, symbol {symbol}");
        let is_accepted: bool = c_accepts(djpeg, &file, &what);
        assert_eq!(is_accepted, symbol <= largest, "djpeg, {what}");
        for (way, decode) in ways {
            let result = decode(&file);
            assert_eq!(result.is_ok(), is_accepted, "{way}, {what}: {result:?}");
        }
    }
}

#[test]
fn dc_symbols_are_limited_as_in_djpeg() {
    let djpeg: PathBuf = require_c_tool!("djpeg");
    let tool: PathBuf = require_c_tool!("cjpeg");
    let picture: PathBuf = require_c_testimage!("testorig.ppm");
    let script = TempFile::new("p4_277.scans");
    script.write_bytes(b"0;\n1;\n2;\n");
    let script: &str = script.path().to_str().unwrap();

    let sequential: Vec<(&str, Decode)> = [&WAYS[..], &[COEFFICIENTS, ROWS]].concat();
    for (kind, args) in [
        ("4:2:0", &["-sample", "2x2"][..]),
        ("4:4:4 with restarts", &["-sample", "1x1", "-restart", "1"]),
        ("optimized", &["-optimize"]),
    ] {
        let jpeg: Vec<u8> = cjpeg(&tool, &picture, args);
        check(&djpeg, kind, &jpeg, 15, &sequential);
    }
    let gray: Vec<u8> = cjpeg(&tool, &picture, &["-grayscale"]);
    check(&djpeg, "gray", &gray, 15, &sequential[..WAYS.len() + 1]);
    // `read_coefficients` takes sequential files of one scan alone.
    let separate: Vec<u8> = cjpeg(&tool, &picture, &["-scans", script]);
    check(&djpeg, "separate scans", &separate, 15, &WAYS);

    let progressive: Vec<(&str, Decode)> =
        [&WAYS[..], &[COEFFICIENTS, ("scan by scan", all_scans)]].concat();
    for (kind, args) in [
        ("progressive", &["-progressive"][..]),
        ("gray progressive", &["-progressive", "-grayscale"]),
    ] {
        check(
            &djpeg,
            kind,
            &cjpeg(&tool, &picture, args),
            15,
            &progressive,
        );
    }

    check(
        &djpeg,
        "12 bits",
        &cjpeg(&tool, &picture, &["-precision", "12"]),
        15,
        &[
            ("strict", |data| precision::decompress_12bit(data).map(drop)),
            ("lenient", |data| {
                precision::decompress_12bit_lenient(data).map(drop)
            }),
            ("planes", |data| {
                raw_data_12::decompress_raw_12(data).map(drop)
            }),
        ],
    );
    check(
        &djpeg,
        "lossless",
        &cjpeg(&tool, &picture, &["-lossless", "1"]),
        16,
        &[
            ("strict", WAYS[0].1),
            ("lenient", WAYS[1].1),
            ("any precision", |data| {
                precision::decompress_lossless_arbitrary(data).map(drop)
            }),
        ],
    );
}

/// A table that no scan reads values with is not looked at: one that no scan
/// names, and one that a refinement scan of the DC values names.
#[test]
fn dc_tables_that_are_not_read_are_not_checked() {
    let djpeg: PathBuf = require_c_tool!("djpeg");
    let tool: PathBuf = require_c_tool!("cjpeg");
    let picture: PathBuf = require_c_testimage!("testorig.ppm");
    // DC table 3 with one code, of 16 bits, for the symbol 255
    let mut table: Vec<u8> = vec![0xFF, 0xC4, 0, 20, 3];
    table.extend([0; 15]);
    table.extend([1, 255]);
    let insert = |mut jpeg: Vec<u8>| -> Vec<u8> {
        jpeg.splice(2..2, table.iter().copied());
        jpeg
    };

    let baseline: Vec<u8> = insert(cjpeg(&tool, &picture, &[]));
    assert!(c_accepts(&djpeg, &baseline, "a table without a scan"));
    for (way, decode) in WAYS.iter().chain([&COEFFICIENTS, &ROWS]) {
        decode(&baseline).unwrap_or_else(|error| panic!("{way}: {error}"));
    }

    let progressive: Vec<u8> = insert(cjpeg(&tool, &picture, &["-progressive"]));
    let mut seen: [usize; 2] = [0; 2];
    for at in markers(&progressive) {
        let components: usize = usize::from(progressive[at + 3]);
        let spectral: usize = at + 4 + 2 * components;
        if progressive[at] != 0xDA || progressive[spectral] != 0 {
            continue;
        }
        let is_refinement: bool = progressive[spectral + 2] >> 4 > 0;
        let mut file: Vec<u8> = progressive.clone();
        for i in 0..components {
            file[at + 5 + 2 * i] = 3 << 4;
        }
        let what: String = format!("refinement: {is_refinement}");
        assert_eq!(c_accepts(&djpeg, &file, &what), is_refinement, "{what}");
        for (way, decode) in WAYS
            .iter()
            .chain([&COEFFICIENTS, &("scan by scan", all_scans as Decode)])
        {
            let result = decode(&file);
            assert_eq!(result.is_ok(), is_refinement, "{way}, {what}: {result:?}");
        }
        seen[usize::from(is_refinement)] += 1;
    }
    assert_eq!(seen, [1, 1]);
}

/// C has no coefficients to read in a lossless file (jdtrans.c:51-52). The
/// refusal says so, whatever symbols and tables the file has.
#[test]
fn lossless_files_have_no_coefficients_as_in_jpegtran() {
    let jpegtran: PathBuf = require_c_tool!("jpegtran");
    let tool: PathBuf = require_c_tool!("cjpeg");
    let picture: PathBuf = require_c_testimage!("testorig.ppm");

    let plain: Vec<u8> = cjpeg(&tool, &picture, &["-lossless", "1"]);
    let with_symbol_16: Vec<u8> = with_dc_symbol(&plain, 16);
    // An AC table 0 whose only code, of one bit, ends a block.
    let mut with_ac_table: Vec<u8> = plain.clone();
    let mut table: Vec<u8> = vec![0xFF, 0xC4, 0, 20, 0x10, 1];
    table.extend([0; 16]);
    with_ac_table.splice(2..2, table);

    for (what, file) in [
        ("as written", &plain),
        ("with the DC symbol 16", &with_symbol_16),
        ("with an AC table", &with_ac_table),
    ] {
        libjpeg_turbo_rs::decompress(file).unwrap_or_else(|error| panic!("{what}: {error}"));

        let input = TempFile::new("p4_277_lossless.jpg");
        input.write_bytes(file);
        let c: Output = Command::new(&jpegtran)
            .arg(input.path())
            .output()
            .expect("run jpegtran");
        assert!(!c.status.success(), "jpegtran, {what}");

        let refusal = "unsupported feature: a lossless JPEG has no DCT coefficients";
        let coefficients = libjpeg_turbo_rs::read_coefficients(file).map(drop);
        assert_eq!(coefficients.unwrap_err().to_string(), refusal, "{what}");
        let turned = libjpeg_turbo_rs::transform(file, libjpeg_turbo_rs::TransformOp::Rot90);
        assert_eq!(turned.unwrap_err().to_string(), refusal, "{what}");
    }
}

//! P4-360: a sequential file may leave out its Huffman tables, whatever the
//! decoder is asked to do with the file's markers.
//!
//! Motion-JPEG frames have no DHT segment. libjpeg-turbo gives every empty
//! table slot the standard table of Annex K when it starts a sequential
//! decode (`std_huff_tables`, called by `jinit_huff_decoder`,
//! `jdhuff.c:823`), and `Decoder::new` does the same.
//! `Decoder::save_markers` and `Decoder::set_marker_processor` then walked
//! the file again for its APP and COM segments and replaced everything the
//! decoder knew with the result, the added tables included. The decode ended
//! with "missing DC Huffman table 0". `read_coefficients` never had them.

mod helpers;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use libjpeg_turbo_rs::{
    read_coefficients, read_header, transform_jpeg_with_options, Decoder, Encoder, HeaderResult,
    Image, MarkerSaveConfig, PixelFormat, Subsampling, TablesOnlyState, TransformOp,
    TransformOptions,
};

const WIDTH: usize = 101;
const HEIGHT: usize = 75;
const COMMENT: &[u8] = b"a comment";

const DHT: u8 = 0xC4;
const SOS: u8 = 0xDA;
const DQT: u8 = 0xDB;
const APP5: u8 = 0xE5;
const APP6: u8 = 0xE6;
const COM: u8 = 0xFE;

fn samples(channels: usize) -> Vec<u8> {
    (0..WIDTH * HEIGHT * channels)
        .map(|i: usize| {
            let (x, y, c) = ((i / channels) % WIDTH, i / (channels * WIDTH), i % channels);
            ((x * 7 + y * 13 + c * 40 + (x * y) % 17) % 256) as u8
        })
        .collect()
}

/// Files whose tables are the standard ones, each with a COM, an APP5 and an
/// APP6 segment behind its SOI marker.
fn files() -> Vec<(&'static str, Vec<u8>)> {
    let (rgb, gray): (Vec<u8>, Vec<u8>) = (samples(3), samples(1));
    let colour = |sampling: Subsampling| {
        Encoder::new(&rgb, WIDTH, HEIGHT, PixelFormat::Rgb).subsampling(sampling)
    };
    [
        ("444", colour(Subsampling::S444)),
        ("422", colour(Subsampling::S422)),
        ("420", colour(Subsampling::S420)),
        ("restart", colour(Subsampling::S420).restart_blocks(5)),
        (
            "gray",
            Encoder::new(&gray, WIDTH, HEIGHT, PixelFormat::Grayscale),
        ),
    ]
    .into_iter()
    .map(|(name, encoder)| {
        let file: Vec<u8> = encoder.encode().expect("encode a file");
        let mut markers: Vec<u8> = Vec::new();
        for (code, body) in [(COM, COMMENT), (APP5, b"five"), (APP6, b"six")] {
            markers.extend_from_slice(&[0xFF, code, 0, body.len() as u8 + 2]);
            markers.extend_from_slice(body);
        }
        (name, [&file[..2], &markers, &file[2..]].concat())
    })
    .collect()
}

/// The segments of a file up to its first scan, and the rest.
fn segments(jpeg: &[u8]) -> (Vec<&[u8]>, &[u8]) {
    let mut found: Vec<&[u8]> = Vec::new();
    let mut at: usize = 2;
    while jpeg[at + 1] != SOS {
        let end: usize = at + 2 + usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
        found.push(&jpeg[at..end]);
        at = end;
    }
    (found, &jpeg[at..])
}

/// The file without the segments that `drop` picks by code and by number
/// among those of its code.
fn without(jpeg: &[u8], drop: impl Fn(u8, usize) -> bool) -> Vec<u8> {
    let (segments, scan) = segments(jpeg);
    let mut kept: Vec<u8> = vec![0xFF, 0xD8];
    let mut seen: BTreeMap<u8, usize> = BTreeMap::new();
    for segment in segments {
        let number: &mut usize = seen.entry(segment[1]).or_default();
        if !drop(segment[1], *number) {
            kept.extend_from_slice(segment);
        }
        *number += 1;
    }
    kept.extend_from_slice(scan);
    kept
}

/// The file without any DHT segment, and without each one of them.
fn stripped(jpeg: &[u8]) -> Vec<(String, Vec<u8>)> {
    let tables: usize = segments(jpeg)
        .0
        .iter()
        .filter(|segment: &&&[u8]| segment[1] == DHT)
        .count();
    assert!(tables >= 2, "one DHT segment to a table");
    let mut files: Vec<(String, Vec<u8>)> = vec![(
        "no DHT".to_string(),
        without(jpeg, |code: u8, _| code == DHT),
    )];
    for table in 0..tables {
        files.push((
            format!("DHT {table} missing"),
            without(jpeg, |code: u8, number: usize| {
                code == DHT && number == table
            }),
        ));
    }
    files
}

fn decode(jpeg: &[u8]) -> Image {
    Decoder::new(jpeg)
        .expect("the header")
        .decode_image()
        .expect("the image")
}

#[test]
fn a_file_without_huffman_tables_decodes_whatever_markers_are_saved() {
    let configs: [(MarkerSaveConfig, usize); 5] = [
        (MarkerSaveConfig::None, 0),
        (MarkerSaveConfig::All, 3),
        (MarkerSaveConfig::AppOnly, 2),
        (MarkerSaveConfig::Specific(vec![COM]), 1),
        (MarkerSaveConfig::WithLimits(BTreeMap::from([(COM, 4)])), 1),
    ];
    for (name, whole) in files() {
        let expected: Vec<u8> = decode(&whole).data;
        for (missing, jpeg) in stripped(&whole) {
            let name: String = format!("{name}, {missing}");
            assert_eq!(decode(&jpeg).data, expected, "{name}");
            for (config, count) in &configs {
                let image: Image = Decoder::new(&jpeg)
                    .expect("the header")
                    .with_save_markers(config.clone())
                    .decode_image()
                    .unwrap_or_else(|e| panic!("{name}, {config:?}: {e}"));
                assert_eq!(image.data, expected, "{name}, {config:?}");
                let saved: usize = image
                    .saved_markers
                    .iter()
                    .filter(|marker| [COM, APP5, APP6].contains(&marker.code))
                    .count();
                assert_eq!(saved, *count, "{name}, {config:?}");
            }
            let image: Image = Decoder::new(&jpeg)
                .expect("the header")
                .with_marker_processor(COM, |_| None)
                .decode_image()
                .unwrap_or_else(|e| panic!("{name}, a marker processor: {e}"));
            assert_eq!(image.data, expected, "{name}, a marker processor");
        }
    }
}

/// The files above decode to the same pixels with stock libjpeg-turbo.
#[test]
fn stock_libjpeg_turbo_gives_the_same_pixels_without_the_tables() {
    let Some(djpeg) = helpers::djpeg_path() else {
        eprintln!("SKIP: djpeg not found");
        return;
    };
    for (name, whole) in files().into_iter().filter(|(name, _)| *name != "gray") {
        for (missing, jpeg) in stripped(&whole) {
            let label: String = format!("p4_360_{name}_{}", missing.replace(' ', "_"));
            let (_, _, stock) = helpers::decode_with_c_djpeg(&djpeg, &jpeg, &label);
            let ours: Image = Decoder::new(&jpeg)
                .expect("the header")
                .with_save_markers(MarkerSaveConfig::All)
                .with_output_format(PixelFormat::Rgb)
                .decode_image()
                .expect("the image");
            assert_eq!(ours.data, stock, "{name}, {missing}");
        }
    }
}

/// Tables that came with an abbreviated datastream are lost in the same way,
/// and an empty slot gets the standard table there as well.
#[test]
fn preloaded_tables_survive_a_second_look_at_the_markers() {
    let (_, whole) = files().swap_remove(2);
    let expected: Vec<u8> = decode(&whole).data;
    let tables_of = |codes: &[u8]| -> Box<TablesOnlyState> {
        let (segments, _) = segments(&whole);
        let mut tables: Vec<u8> = vec![0xFF, 0xD8];
        for segment in segments {
            if codes.contains(&segment[1]) {
                tables.extend_from_slice(segment);
            }
        }
        tables.extend_from_slice(&[0xFF, 0xD9]);
        match read_header(&tables).expect("a tables-only datastream") {
            HeaderResult::TablesOnly(state) => state,
            HeaderResult::Image(_) => panic!("no image in there"),
        }
    };
    let body: Vec<u8> = without(&whole, |code: u8, _| matches!(code, DQT | DHT));
    for codes in [&[DQT, DHT][..], &[DQT][..]] {
        for config in [MarkerSaveConfig::None, MarkerSaveConfig::All] {
            let image: Image = Decoder::new_with_tables(&body, &tables_of(codes))
                .expect("the body")
                .with_save_markers(config.clone())
                .decode_image()
                .unwrap_or_else(|e| panic!("tables {codes:02X?}, {config:?}: {e}"));
            assert_eq!(image.data, expected, "tables {codes:02X?}, {config:?}");
        }
    }
}

/// A second processor does not take the segments of the first one away.
#[test]
fn every_marker_processor_is_called() {
    let (_, whole) = files().swap_remove(0);
    let calls: Arc<[AtomicUsize; 2]> = Arc::new([AtomicUsize::new(0), AtomicUsize::new(0)]);
    let mut decoder: Decoder<'_> = Decoder::new(&whole).expect("the header");
    decoder.save_markers(MarkerSaveConfig::Specific(vec![COM]));
    for (processor, code) in [APP5, APP6].into_iter().enumerate() {
        let calls: Arc<[AtomicUsize; 2]> = Arc::clone(&calls);
        decoder.set_marker_processor(code, move |_| {
            calls[processor].fetch_add(1, Ordering::Relaxed);
            None
        });
    }
    let image: Image = decoder.decode_image().expect("the image");
    assert_eq!(calls[0].load(Ordering::Relaxed), 1, "APP5");
    assert_eq!(calls[1].load(Ordering::Relaxed), 1, "APP6");
    let codes: Vec<u8> = image
        .saved_markers
        .iter()
        .map(|marker| marker.code)
        .collect();
    assert_eq!(codes, [COM, APP5, APP6]);
}

/// The readers of raw data and coefficients, and the transforms, as well:
/// `jpegtran` takes such a file.
#[test]
fn raw_data_coefficients_and_transforms_need_no_tables_either() {
    let options: TransformOptions = TransformOptions {
        op: TransformOp::HFlip,
        ..Default::default()
    };
    let transform = |jpeg: &[u8]| transform_jpeg_with_options(jpeg, &options);
    let coefficients = |jpeg: &[u8]| {
        read_coefficients(jpeg).map(|read| {
            read.components
                .into_iter()
                .map(|component| component.blocks)
                .collect::<Vec<_>>()
        })
    };
    let jpegtran = helpers::jpegtran_path();
    for (name, whole) in files() {
        let raw: Vec<Vec<u8>> = Decoder::new(&whole)
            .and_then(|decoder: Decoder<'_>| decoder.decode_raw())
            .expect("raw data")
            .planes;
        let blocks = coefficients(&whole).expect("coefficients");
        let flipped: Vec<u8> = decode(&transform(&whole).expect("a transform")).data;
        for (missing, jpeg) in stripped(&whole) {
            let name: String = format!("{name}, {missing}");
            let planes: Vec<Vec<u8>> = Decoder::new(&jpeg)
                .and_then(|decoder: Decoder<'_>| decoder.decode_raw())
                .unwrap_or_else(|e| panic!("{name}: {e}"))
                .planes;
            assert_eq!(planes, raw, "{name}");
            let read = coefficients(&jpeg).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(read == blocks, "{name}: other coefficients");
            let ours: Vec<u8> = transform(&jpeg).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(decode(&ours).data, flipped, "{name}");
            match &jpegtran {
                Some(jpegtran) => {
                    let label: String = format!("p4_360_tran_{}", name.replace([' ', ','], "_"));
                    let stock: Vec<u8> = helpers::transform_with_c_jpegtran(
                        jpegtran,
                        &jpeg,
                        &["-flip", "horizontal", "-copy", "none"],
                        &label,
                    );
                    assert_eq!(decode(&stock).data, flipped, "{name}: stock jpegtran");
                }
                None => eprintln!("SKIP: jpegtran not found"),
            }
        }
    }
}

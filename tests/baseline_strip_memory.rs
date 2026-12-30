//! P4-218: regression test pinning the O(width * strip_height) working-set
//! memory bound for sequential baseline `decompress_into` / `decode_image_into`
//! (and `decompress_to` peak above output buffer).
//!
//! Uses a counting global allocator (same shape as
//! `experiments/downstream/consumer/src/alloc_counter.rs`) in its own test
//! binary with a single `#[test]` so no concurrent test thread perturbs the
//! measurement.

#![cfg(not(target_arch = "wasm32"))]

mod helpers;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::io::Write;
use std::process::{Command, Stdio};

use libjpeg_turbo_rs::{
    compress, decompress_into, decompress_raw, decompress_to, output_buffer_size, Decoder, Encoder,
    PixelFormat, Subsampling,
};

/// The window of the Huffman decoder and the blocks of one MCU, the same for a
/// picture of any size (`src/decode/mcu_runs.rs`). Measured: 5,528 B.
const ENTROPY_WINDOW: usize = 6 * 1024;

/// Its tables for two pairs of a DC and an AC table, where a file has tables of
/// its own: 21,000 B a pair. (Those of Annex K are made once per process.)
const OWN_ENTROPY_TABLES: usize = 2 * 21 * 1024;

struct CountingAllocator;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static LIVE_BYTES: Cell<usize> = const { Cell::new(0) };
    static PEAK_BYTES: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc(size: usize) {
    TRACKING.with(|on| {
        if on.get() {
            LIVE_BYTES.with(|live| {
                let now: usize = live.get().saturating_add(size);
                live.set(now);
                PEAK_BYTES.with(|peak| {
                    if now > peak.get() {
                        peak.set(now);
                    }
                });
            });
        }
    });
}

fn record_dealloc(size: usize) {
    TRACKING.with(|on| {
        if on.get() {
            LIVE_BYTES.with(|live| live.set(live.get().saturating_sub(size)));
        }
    });
}

// SAFETY: forwards every allocation to `System` unchanged; bookkeeping touches
// only `const`-initialized thread-locals that never allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_dealloc(layout.size());
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_dealloc(layout.size());
        record_alloc(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// Measure peak live heap bytes allocated during `f`.
fn peak_during<F: FnOnce()>(f: F) -> usize {
    LIVE_BYTES.with(|l| l.set(0));
    PEAK_BYTES.with(|p| p.set(0));
    TRACKING.with(|on| on.set(true));
    f();
    TRACKING.with(|on| on.set(false));
    PEAK_BYTES.with(Cell::get)
}

fn decode_with_djpeg(
    djpeg: &std::path::Path,
    jpeg: &[u8],
    extra_args: &[&str],
    allow_warning_exit: bool,
) -> Vec<u8> {
    let mut tmp = tempfile::NamedTempFile::new().expect("create temp JPEG");
    tmp.write_all(jpeg).expect("write temp JPEG");
    let output = Command::new(djpeg)
        .args(extra_args)
        .arg(tmp.path())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn djpeg");
    let ok: bool = if allow_warning_exit {
        matches!(output.status.code(), Some(0) | Some(2))
    } else {
        output.status.success()
    };
    assert!(
        ok,
        "djpeg {:?} failed (code {:?}): {}",
        extra_args,
        output.status.code(),
        String::from_utf8_lossy(&output.stderr)
    );
    let raw: &[u8] = &output.stdout;
    // Parse PNM header (`P5` or `P6` + width + height + maxval).
    let mut pos: usize = 0;
    let mut tokens: usize = 0;
    while tokens < 4 && pos < raw.len() {
        if raw[pos] == b'#' {
            while pos < raw.len() && raw[pos] != b'\n' {
                pos += 1;
            }
        } else if raw[pos].is_ascii_whitespace() {
            pos += 1;
        } else {
            while pos < raw.len() && !raw[pos].is_ascii_whitespace() {
                pos += 1;
            }
            tokens += 1;
            if tokens == 4 {
                pos += 1;
            }
        }
    }
    assert_eq!(tokens, 4, "malformed PNM header from djpeg");
    raw[pos..].to_vec()
}

/// 2048x2048 (4.2 MP): whole-frame planes are 6.0 MiB (6.3 MB) for 4:2:0 and
/// 4.0 MiB (4.2 MB) for grayscale, whereas a single iMCU strip is <= 96 KiB
/// (~65-440x smaller).
const WIDTH: usize = 2048;
const HEIGHT: usize = 2048;

#[test]
fn baseline_decompress_into_working_set_is_one_imcu_strip() {
    // Non-trivial texture so entropy coding touches real AC runs and tables.
    let mut rgb_source: Vec<u8> = Vec::with_capacity(WIDTH * HEIGHT * 3);
    let mut gray_source: Vec<u8> = Vec::with_capacity(WIDTH * HEIGHT);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let r: u8 = ((x.wrapping_mul(7) ^ y.wrapping_mul(13)) & 0xFF) as u8;
            let g: u8 = ((x.wrapping_add(y.wrapping_mul(3))) & 0xFF) as u8;
            let b: u8 = ((x.wrapping_mul(5).wrapping_sub(y)) & 0xFF) as u8;
            rgb_source.extend_from_slice(&[r, g, b]);
            gray_source.push(r);
        }
    }

    let djpeg: Option<std::path::PathBuf> = helpers::optional_c_tool("djpeg");
    if djpeg.is_none() {
        eprintln!("SKIP: djpeg not found; skipping C cross-validation in baseline_strip_memory");
    }

    // Meter sanity: whole-frame `decompress_raw` holds >= WIDTH * HEIGHT bytes.
    let jpeg_420: Vec<u8> = compress(
        &rgb_source,
        WIDTH,
        HEIGHT,
        PixelFormat::Rgb,
        85,
        Subsampling::S420,
    )
    .expect("encode 4:2:0");
    let raw_peak: usize = peak_during(|| {
        let raw = decompress_raw(&jpeg_420).expect("decode_raw");
        assert!(!raw.planes.is_empty());
    });
    assert!(
        raw_peak >= WIDTH * HEIGHT,
        "counting allocator meter broken: decode_raw peak {raw_peak} < {}",
        WIDTH * HEIGHT
    );

    struct Case {
        label: &'static str,
        subsamp: Subsampling,
        enc_fmt: PixelFormat,
        dec_fmt: PixelFormat,
        fast_upsample: bool,
        merged_upsample: bool,
        crop: Option<(usize, usize)>,
        truncate_lenient: bool,
    }

    let cases: &[Case] = &[
        Case {
            label: "4:2:0 RGB",
            subsamp: Subsampling::S420,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgb,
            fast_upsample: false,
            merged_upsample: false,
            crop: None,
            truncate_lenient: false,
        },
        Case {
            label: "4:2:0 RGBA",
            subsamp: Subsampling::S420,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgba,
            fast_upsample: false,
            merged_upsample: false,
            crop: None,
            truncate_lenient: false,
        },
        Case {
            label: "4:2:0 fast_upsample",
            subsamp: Subsampling::S420,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgb,
            fast_upsample: true,
            merged_upsample: false,
            crop: None,
            truncate_lenient: false,
        },
        Case {
            label: "4:2:0 merged RGB",
            subsamp: Subsampling::S420,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgb,
            fast_upsample: false,
            merged_upsample: true,
            crop: None,
            truncate_lenient: false,
        },
        Case {
            label: "4:2:0 merged RGB565",
            subsamp: Subsampling::S420,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgb565,
            fast_upsample: false,
            merged_upsample: true,
            crop: None,
            truncate_lenient: false,
        },
        Case {
            label: "4:2:2 RGB",
            subsamp: Subsampling::S422,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgb,
            fast_upsample: false,
            merged_upsample: false,
            crop: None,
            truncate_lenient: false,
        },
        Case {
            label: "4:2:2 merged RGB",
            subsamp: Subsampling::S422,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgb,
            fast_upsample: false,
            merged_upsample: true,
            crop: None,
            truncate_lenient: false,
        },
        Case {
            label: "4:4:4 RGB",
            subsamp: Subsampling::S444,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgb,
            fast_upsample: false,
            merged_upsample: false,
            crop: None,
            truncate_lenient: false,
        },
        Case {
            label: "4:4:0 RGB",
            subsamp: Subsampling::S440,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgb,
            fast_upsample: false,
            merged_upsample: false,
            crop: None,
            truncate_lenient: false,
        },
        Case {
            label: "4:1:1 RGB",
            subsamp: Subsampling::S411,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgb,
            fast_upsample: false,
            merged_upsample: false,
            crop: None,
            truncate_lenient: false,
        },
        Case {
            label: "Gray L8",
            subsamp: Subsampling::S444,
            enc_fmt: PixelFormat::Grayscale,
            dec_fmt: PixelFormat::Grayscale,
            fast_upsample: false,
            merged_upsample: false,
            crop: None,
            truncate_lenient: false,
        },
        Case {
            label: "Gray->RGB",
            subsamp: Subsampling::S444,
            enc_fmt: PixelFormat::Grayscale,
            dec_fmt: PixelFormat::Rgb,
            fast_upsample: false,
            merged_upsample: false,
            crop: None,
            truncate_lenient: false,
        },
        Case {
            label: "4:2:0 crop fancy",
            subsamp: Subsampling::S420,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgb,
            fast_upsample: false,
            merged_upsample: false,
            crop: Some((256, 1024)),
            truncate_lenient: false,
        },
        Case {
            label: "4:2:0 crop merged",
            subsamp: Subsampling::S420,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgb,
            fast_upsample: false,
            merged_upsample: true,
            crop: Some((256, 1024)),
            truncate_lenient: false,
        },
        Case {
            label: "Gray L8 crop",
            subsamp: Subsampling::S444,
            enc_fmt: PixelFormat::Grayscale,
            dec_fmt: PixelFormat::Grayscale,
            fast_upsample: false,
            merged_upsample: false,
            crop: Some((256, 1024)),
            truncate_lenient: false,
        },
        Case {
            label: "4:2:0 lenient truncated",
            subsamp: Subsampling::S420,
            enc_fmt: PixelFormat::Rgb,
            dec_fmt: PixelFormat::Rgb,
            fast_upsample: false,
            merged_upsample: false,
            crop: None,
            truncate_lenient: true,
        },
    ];

    for case in cases {
        let src: &[u8] = if case.enc_fmt == PixelFormat::Grayscale {
            &gray_source
        } else {
            &rgb_source
        };
        let mut jpeg: Vec<u8> =
            compress(src, WIDTH, HEIGHT, case.enc_fmt, 85, case.subsamp).expect("encode case");
        if case.truncate_lenient {
            jpeg.truncate(jpeg.len() * 3 / 4);
        }

        let configure = |dec: &mut Decoder<'_>| {
            dec.set_output_format(case.dec_fmt);
            dec.set_fast_upsample(case.fast_upsample);
            dec.set_merged_upsample(case.merged_upsample);
            dec.set_lenient(case.truncate_lenient);
            if let Some((cx, cw)) = case.crop {
                dec.set_crop(cx, cw);
            }
        };

        let out_size: usize = {
            let mut dec = Decoder::new(&jpeg).expect("header");
            configure(&mut dec);
            dec.output_buffer_size().expect("size")
        };
        let mut caller_buf: Vec<u8> = vec![0u8; out_size];

        // Exact strip scratch size for one iMCU row of every component.
        let geom = Decoder::new(&jpeg)
            .unwrap()
            .into_raw_strips()
            .unwrap()
            .geometry()
            .clone();
        let strip_scratch: usize = geom
            .components
            .iter()
            .map(|c| c.padded_width * c.rows_per_strip)
            .sum();
        // Tolerance grounded in measurement (2026-12-03, aarch64-darwin):
        // fixed per-decode metadata + Huffman LUTs peak at 9,514 B (Gray L8)
        // and ~18,590 B (3-component YCbCr); 32 KiB allows headroom for
        // platform allocator rounding and lenient warning vectors while still
        // sitting >40x below a whole-frame plane (4.0-6.0 MiB).
        // 6 * WIDTH covers either upsample+border arena (5 * WIDTH) or merged
        // RGB565 pair scratch (6 * WIDTH).
        let strip_budget: usize = strip_scratch + 6 * WIDTH + 32 * 1024;

        let default_opts: bool = !case.fast_upsample
            && !case.merged_upsample
            && case.crop.is_none()
            && !case.truncate_lenient;

        let into_peak: usize = peak_during(|| {
            if default_opts {
                let info =
                    decompress_into(&jpeg, case.dec_fmt, &mut caller_buf).expect("decompress_into");
                assert_eq!(info.bytes_written, out_size);
            } else {
                let mut dec = Decoder::new(&jpeg).expect("header");
                configure(&mut dec);
                let info = dec
                    .decode_image_into(&mut caller_buf)
                    .expect("decode_image_into");
                assert_eq!(info.bytes_written, out_size);
            }
        });

        let owned_peak: usize = peak_during(|| {
            let mut dec = Decoder::new(&jpeg).expect("header");
            configure(&mut dec);
            let img = dec.decode_image().expect("decode_image");
            assert_eq!(img.data.len(), out_size);
        });

        eprintln!(
            "[{}] into_peak={into_peak} B (budget={strip_budget} B), owned_peak={owned_peak} B (out={out_size} B, delta={} B)",
            case.label,
            owned_peak.saturating_sub(out_size)
        );
        assert!(
            into_peak <= strip_budget,
            "[{}] decompress_into peak {into_peak} B exceeds one-strip budget {strip_budget} B \
             (whole-frame plane would be >= {} B)",
            case.label,
            WIDTH * HEIGHT
        );
        assert!(
            owned_peak <= out_size + strip_budget,
            "[{}] decompress_to peak {owned_peak} B exceeds out_size ({out_size}) + strip_budget ({strip_budget})",
            case.label
        );

        // Byte-identity against `decompress_to` and C `djpeg`.
        if default_opts {
            let owned = decompress_to(&jpeg, case.dec_fmt).expect("decompress_to");
            assert_eq!(
                caller_buf, owned.data,
                "[{}] into vs owned mismatch",
                case.label
            );
        }
        if let Some(djpeg_path) = djpeg.as_deref() {
            if case.dec_fmt == PixelFormat::Rgb || case.dec_fmt == PixelFormat::Grayscale {
                let mut args: Vec<String> = Vec::new();
                if case.fast_upsample || case.merged_upsample {
                    args.push(String::from("-nosmooth"));
                }
                if case.enc_fmt == PixelFormat::Grayscale && case.dec_fmt == PixelFormat::Rgb {
                    args.push(String::from("-rgb"));
                }
                if let Some((cx, cw)) = case.crop {
                    args.push(String::from("-crop"));
                    args.push(format!("{cw}x{HEIGHT}+{cx}+0"));
                }
                let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
                let c_pixels: Vec<u8> =
                    decode_with_djpeg(djpeg_path, &jpeg, &arg_refs, case.truncate_lenient);
                assert_eq!(
                    caller_buf, c_pixels,
                    "[{}] pixel mismatch vs C djpeg",
                    case.label
                );
            }
        }
    }
    // Also pin strip routing for non-uniform chroma (`Nearest`) and
    // 1-component `2x2`-sampled grayscale (`SingleComponent` with `v=2`).
    let non_uniform_jpeg: Vec<u8> = Encoder::new(&rgb_source, WIDTH, HEIGHT, PixelFormat::Rgb)
        .quality(85)
        .sampling_factors(vec![(4, 1), (4, 1), (1, 1)])
        .encode()
        .expect("encode non-uniform chroma");
    let sz: usize = output_buffer_size(&non_uniform_jpeg, PixelFormat::Rgb).expect("size");
    let mut out: Vec<u8> = vec![0u8; sz];
    let peak: usize = peak_during(|| {
        let info = decompress_into(&non_uniform_jpeg, PixelFormat::Rgb, &mut out)
            .expect("non-uniform into");
        assert_eq!(info.bytes_written, sz);
    });
    let budget: usize = (WIDTH * 8 * 2 + (WIDTH / 4) * 8) + 2 * WIDTH + 32 * 1024;
    eprintln!("[non-uniform 4x1,4x1,1x1] into_peak={peak} B (budget={budget} B)");
    assert!(
        peak <= budget,
        "non-uniform chroma peak {peak} B exceeded strip budget {budget} B"
    );

    let gray_2x2_jpeg: Vec<u8> = Encoder::new(&gray_source, WIDTH, HEIGHT, PixelFormat::Grayscale)
        .quality(85)
        .sampling_factors(vec![(2, 2)])
        .encode()
        .expect("encode gray 2x2");
    let gsz: usize = output_buffer_size(&gray_2x2_jpeg, PixelFormat::Grayscale).expect("size");
    let mut gout: Vec<u8> = vec![0xA5u8; gsz];
    let gpeak: usize = peak_during(|| {
        let info = decompress_into(&gray_2x2_jpeg, PixelFormat::Grayscale, &mut gout)
            .expect("gray 2x2 into");
        assert_eq!(info.bytes_written, gsz);
    });
    let gbudget: usize = WIDTH * 16 + 32 * 1024;
    eprintln!("[gray 2x2 end-to-end] into_peak={gpeak} B (budget={gbudget} B)");
    assert!(
        gpeak <= gbudget,
        "gray 2x2 end-to-end peak {gpeak} B exceeded strip budget {gbudget} B"
    );
    // Verify aligned 2x2 pixels outside the memory meter against decompress_to and C djpeg.
    let g22_owned = decompress_to(&gray_2x2_jpeg, PixelFormat::Grayscale).expect("gray 2x2 owned");
    assert_eq!(gout, g22_owned.data, "gray 2x2 end-to-end: into != owned");
    if let Some(djpeg_path) = djpeg.as_deref() {
        let c_g22: Vec<u8> = decode_with_djpeg(djpeg_path, &gray_2x2_jpeg, &[], false);
        assert_eq!(gout, c_g22, "gray 2x2 end-to-end: mismatch vs C djpeg");
    }

    // Huffman tables of the file's own cost a constant, not a plane.
    let own_tables: Vec<u8> = Encoder::new(&rgb_source, WIDTH, HEIGHT, PixelFormat::Rgb)
        .quality(85)
        .subsampling(Subsampling::S420)
        .optimize_huffman(true)
        .encode()
        .expect("encode with optimized tables");
    let mut out: Vec<u8> = vec![0; WIDTH * HEIGHT * 3];
    let peak: usize = peak_during(|| {
        decompress_into(&own_tables, PixelFormat::Rgb, &mut out).expect("optimized tables");
    });
    // One strip of 4:2:0 (WIDTH * 16 * 3 / 2) and the constants of the cases above
    let budget: usize = WIDTH * 24 + 6 * WIDTH + 32 * 1024 + OWN_ENTROPY_TABLES;
    eprintln!("[4:2:0 RGB, tables of its own] into_peak={peak} B (budget={budget} B)");
    assert!(
        peak <= budget,
        "optimized tables: peak {peak} B, budget {budget} B"
    );
    if let Some(djpeg_path) = djpeg.as_deref() {
        let c_out: Vec<u8> = decode_with_djpeg(djpeg_path, &own_tables, &[], false);
        assert_eq!(out, c_out, "optimized tables: mismatch vs C djpeg");
    }

    // Pin the aligned grayscale zero-strip-scratch fast path on both 1x1 and
    // 2x2 sampling: meter `decode_image_into` on an already-parsed Decoder so
    // any regression that allocates a pixel strip buffer (WIDTH * 8 = 16,384 B
    // for 1x1 or WIDTH * 16 = 32,768 B for 2x2) fails immediately.
    let gray_1x1_jpeg: Vec<u8> = compress(
        &gray_source,
        WIDTH,
        HEIGHT,
        PixelFormat::Grayscale,
        85,
        Subsampling::S420,
    )
    .expect("encode gray 1x1");
    for (label, jpeg_bytes, strip_bytes) in [
        ("aligned gray 1x1 direct", &gray_1x1_jpeg, WIDTH * 8),
        ("aligned gray 2x2 direct", &gray_2x2_jpeg, WIDTH * 16),
    ] {
        gout.fill(0x5Au8);
        let mut dec = Decoder::new(jpeg_bytes).expect("header");
        dec.set_output_format(PixelFormat::Grayscale);
        let decode_peak: usize = peak_during(|| {
            let info = dec.decode_image_into(&mut gout).expect("aligned gray into");
            assert_eq!(info.bytes_written, gsz);
        });
        eprintln!("[{label}] decode_peak={decode_peak} B (one strip would be {strip_bytes} B)");
        // On an already-parsed Decoder only the Huffman decoder's window is
        // allocated (samples are written straight into `gout`); that is well
        // below a single strip buffer (WIDTH * 8 = 16,384 B), so any regression
        // to strip-scratch + copy shows.
        assert!(
            decode_peak < strip_bytes / 2 && decode_peak <= ENTROPY_WINDOW,
            "[{label}] decode_image_into allocated {decode_peak} B on aligned grayscale \
             (expected <= {ENTROPY_WINDOW} B, zero pixel strip scratch vs {strip_bytes} B strip)"
        );
        if let Some(djpeg_path) = djpeg.as_deref() {
            let c_gray: Vec<u8> = decode_with_djpeg(djpeg_path, jpeg_bytes, &[], false);
            assert_eq!(gout, c_gray, "[{label}] pixel mismatch vs C djpeg");
        }
    }

    // A gray picture that is narrower than its blocks decodes several strips at
    // a time, 4,096 B together. Under a memory limit they hold no more than the
    // pixels that the limit was compared with, 1,024 B here.
    const NARROW_LIMIT: usize = 2048;
    let narrow: Vec<u8> = Encoder::new(&gray_source[..1024], 1, 1024, PixelFormat::Grayscale)
        .encode()
        .expect("encode narrow gray");
    let [(peak_without, pixels), (peak_with, limited_pixels)] =
        [None, Some(NARROW_LIMIT)].map(|limit| {
            let mut decoder = Decoder::new(&narrow).expect("header");
            if let Some(limit) = limit {
                decoder.set_max_memory(limit);
            }
            let mut pixels: Vec<u8> = Vec::new();
            let peak: usize =
                peak_during(|| pixels = decoder.decode_image().expect("narrow gray").data);
            (peak, pixels)
        });
    eprintln!("[narrow gray] peak={peak_without} B, with a limit {peak_with} B");
    assert_eq!(peak_without - peak_with, 4096 - 1024, "narrow gray strips");
    assert!(
        peak_with <= NARROW_LIMIT,
        "narrow gray: peak {peak_with} B, limit {NARROW_LIMIT} B"
    );
    assert_eq!(limited_pixels, pixels, "narrow gray under a limit");
    if let Some(djpeg_path) = djpeg.as_deref() {
        let c_pixels: Vec<u8> = decode_with_djpeg(djpeg_path, &narrow, &[], false);
        assert_eq!(limited_pixels, c_pixels, "narrow gray vs C djpeg");
    }
}

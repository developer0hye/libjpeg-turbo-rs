//! P4-141 criterion 1: what the library does *after* the allocator refuses.
//!
//! The criterion names "post-allocation-failure state" as a surface no job
//! covered, and the reason is that nothing in this repository could produce the
//! state at all: every existing test asks the allocator for what it can supply.
//! The fallible-allocation work (P4-136, P4-144 and P4-216) routes
//! selected input-derived allocations through `common::try_alloc`.
//! An allocator refusing a buffer can leave partially built objects.
//! The limit checks in `tests/decode_limits.rs` run before allocation
//! and therefore cannot test this state.
//!
//! So this suite injects the refusal. A `#[global_allocator]` fails any
//! allocation of an **exact size** armed **on the calling thread only**, so one
//! test's injection cannot reach another's (libtest runs them in parallel) and
//! the harness's own allocations are never refused. The size is exact rather
//! than a threshold because every buffer refused here comes from
//! `try_reserve_exact` or, for the owned output and zero-filled planes,
//! `try_zeroed_bytes`'s `alloc_zeroed` (which the allocator below also
//! intercepts), and a `>=` rule would also catch whatever else happens
//! to be large — including an *infallible* allocation, which aborts the process
//! instead of failing an assertion.
//!
//! The tests verify that the injector fired and that required storage
//! failures return `AllocationFailed`. Optional compaction can instead
//! keep the original, complete JPEG. For stateful decoders we exercise
//! the same decoder again. Stateless operations can be retried after the
//! injector has been disarmed.
//!
//! Under Miri the cleanup and retries matter. A refusal path that
//! leaves a `Vec` with a length covering unwritten bytes, or frees a buffer the
//! object still references, is invisible to a native run that happens not to
//! read the wrong byte; the interpreter reports it. This suite is in the Miri
//! job for that reason, and it runs on every native leg too, where it is a
//! plain error-path test.
//!
//! `selftest_the_injector_refuses_exactly_what_it_is_armed_for` is the committed proof
//! that the mechanism is armed — the shape the C-ABI misuse harness needed after
//! its guard pages turned out to be inert (P4-141, 2026-09-09).

#![cfg(not(target_arch = "wasm32"))]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use libjpeg_turbo_rs::{
    compress, decompress, read_coefficients, write_coefficients_progressive, Decoder, Encoder,
    Image, JpegCoefficients, JpegError, PixelFormat, ProgressiveDecoder, Subsampling,
};

thread_local! {
    /// The exact allocation size refused on this thread, if any.
    ///
    /// An exact size rather than a threshold. A `size >= threshold` rule refuses
    /// whatever else happens to be large, and every *infallible* allocation it
    /// catches aborts the process — which is a `SIGABRT` with no assertion
    /// message, the failure mode P4-209 demonstrated. Every size this suite
    /// refuses comes from `try_reserve_exact`, `try_filled_vec` or
    /// `try_zeroed_bytes`, so it is
    /// exactly predictable, and naming it means an unrelated allocation of a
    /// different size cannot be caught by accident (rust-code-reviewer,
    /// 2026-09-09).
    static REFUSE_SIZE: Cell<Option<usize>> = const { Cell::new(None) };
    /// How many allocations this thread has refused.
    static REFUSALS: Cell<usize> = const { Cell::new(0) };
}

struct RefusingAllocator;

// SAFETY: every path either forwards to `System` unchanged or returns null,
// which `GlobalAlloc` documents as the failure signal; `dealloc` is never
// intercepted, `realloc` refuses on the *new* size and leaves the caller's block
// untouched and owned, and nothing here forges a reference or assumes a layout.
//
// Consulting the thread-local state cannot re-enter the allocator: a
// `const`-initialised `Cell` with no destructor lowers to native
// `#[thread_local]` storage on every target this suite runs on (Linux, macOS and
// Windows; wasm32 is excluded above), so `LocalKey::with` neither boxes the value
// on first access nor registers a destructor. On a hypothetical target without
// native TLS the first access would allocate, and refusing that allocation would
// recurse.
unsafe impl GlobalAlloc for RefusingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refuse(layout.size()) {
            return core::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // A grow through `try_reserve_exact` on a `Vec` that already owns
        // capacity arrives here, not in `alloc`. Refusing only `alloc` would
        // have left every `Vec::try_reserve` on a non-empty buffer unrefusable.
        if refuse(new_size) {
            return core::ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if refuse(layout.size()) {
            return core::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }
}

fn refuse(size: usize) -> bool {
    REFUSE_SIZE.with(|armed| {
        if armed.get() == Some(size) {
            REFUSALS.with(|count| count.set(count.get() + 1));
            true
        } else {
            false
        }
    })
}

#[global_allocator]
static GLOBAL: RefusingAllocator = RefusingAllocator;

/// Disarms the injector when it goes out of scope.
///
/// A `Drop` guard rather than a straight-line restore, so that an unwinding
/// `body` cannot leave the thread armed for whatever libtest runs next.
///
/// What it does **not** do is protect the panic runtime: a payload is allocated
/// and a message formatted inside `body`'s own frame, before unwinding reaches
/// this guard. The first version of this comment claimed otherwise
/// (rust-code-reviewer, 2026-09-09). Refusing exactly one size, rather than
/// everything above a threshold, is what keeps that allocation out of the
/// injector's way.
struct Armed;

impl Drop for Armed {
    fn drop(&mut self) {
        REFUSE_SIZE.with(|armed| armed.set(None));
    }
}

/// Run `body` with allocations of exactly `size` bytes refused, returning its
/// value and how many refusals it caused.
///
/// The thread-local cells are touched before arming so that their own
/// first-access bookkeeping, if any, is never the allocation that gets refused.
fn with_refusals_of<T>(size: usize, body: impl FnOnce() -> T) -> (T, usize) {
    REFUSALS.with(|count| count.set(0));
    REFUSE_SIZE.with(|armed| armed.set(None));

    let guard: Armed = Armed;
    REFUSE_SIZE.with(|armed| armed.set(Some(size)));
    let value: T = body();
    drop(guard);

    (value, REFUSALS.with(|count| count.get()))
}

/// Side of the progressive fixtures.
const SIDE: usize = 32;

/// The progressive destination image: `width * height * 3` bytes, allocated by
/// `try_zeroed_bytes` in `api::progressive_output` and therefore refusable.
const PIXELS_BYTES: usize = SIDE * SIDE * 3;

/// Bytes of ICC profile to embed for the metadata case. `common::icc`
/// reassembles the chunks into one `try_reserved_vec` of exactly this size.
///
/// Deliberately not a round number. The exact-size rule exists so an
/// *infallible* allocation is never refused — that is a `SIGABRT` with no
/// assertion message rather than a test failure — and a power of two is exactly
/// what `RawVec`'s doubling growth and fixed-size buffers land on. 16 KiB was
/// the first draft; the profile is synthetic, so nothing is lost by choosing a
/// size no growth policy produces (rust-code-reviewer, 2026-09-09). The
/// destination sizes below cannot be chosen so freely — they are fixed by the
/// fixture geometry that gives those images a C oracle — which is what the
/// refusal-count assertions are for.
const ICC_BYTES: usize = 16_007;

fn gradient_rgb(width: usize, height: usize) -> Vec<u8> {
    let mut pixels: Vec<u8> = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            pixels.push(((x * 7 + y * 3) % 256) as u8);
            pixels.push(((x * 3 + y * 7 + 50) % 256) as u8);
            pixels.push(((x * 5 + y * 5 + 100) % 256) as u8);
        }
    }
    pixels
}

/// Side of the fixture in the mainline and vertical-crop tests. 64 rather than 32 so its
/// 12288-byte destination is a size nothing else in that decode allocates —
/// at 32x32 the destination is 3072 bytes, and the ICC case already refuses on
/// that path's numbers.
const MAINLINE_SIDE: usize = 64;

/// The reference decode below is our own decoder, so say where the C oracle for
/// these bytes lives: without an ICC profile this is byte-for-byte the fixture
/// `tests/miri_public_api.rs` hands to `djpeg` in
/// `djpeg_agrees_with_every_fixture_this_suite_builds` (same pixels, quality and
/// subsampling), and that test requires diff = 0.
fn progressive_fixture(icc: Option<&[u8]>) -> Vec<u8> {
    let pixels: Vec<u8> = gradient_rgb(SIDE, SIDE);
    let mut encoder: Encoder<'_> = Encoder::new(&pixels, SIDE, SIDE, PixelFormat::Rgb)
        .quality(75)
        .subsampling(Subsampling::S420)
        .progressive(true);
    if let Some(profile) = icc {
        encoder = encoder.icc_profile(profile);
    }
    encoder.encode().expect("progressive encode")
}

/// A deterministic blob the size of a real ICC profile, with the four-byte
/// big-endian size field a profile starts with so the decoder keeps it.
fn icc_profile() -> Vec<u8> {
    let mut profile: Vec<u8> = Vec::with_capacity(ICC_BYTES);
    profile.extend_from_slice(&(ICC_BYTES as u32).to_be_bytes());
    while profile.len() < ICC_BYTES {
        profile.push((profile.len() % 251) as u8);
    }
    profile
}

/// The mechanism, proved before anything relies on it.
#[test]
fn selftest_the_injector_refuses_exactly_what_it_is_armed_for() {
    let armed: usize = 4096;

    let (outcomes, count) = with_refusals_of(armed, || {
        let mut refused: Vec<u8> = Vec::new();
        let mut allowed: Vec<u8> = Vec::new();
        (
            refused.try_reserve_exact(armed).is_err(),
            // One byte off the armed size: an exact-match injector must let it
            // through, which is what keeps an unrelated allocation from being
            // caught by accident.
            allowed.try_reserve_exact(armed + 1).is_ok(),
        )
    });
    assert!(
        outcomes.0,
        "the injector allowed an allocation it was armed for"
    );
    assert!(
        outcomes.1,
        "the injector refused a size it was not armed for"
    );
    assert_eq!(count, 1, "exactly one refusal expected");

    // And it is off again afterwards, so a later test in this binary is not
    // running against a still-armed allocator.
    let mut buffer: Vec<u8> = Vec::new();
    buffer
        .try_reserve_exact(armed)
        .expect("allocator refuses after disarming");
    assert_eq!(
        REFUSALS.with(|count| count.get()),
        1,
        "no refusal may happen after disarming"
    );
}

/// The half-built object case: a `ProgressiveDecoder` whose `output()` was
/// refused mid-reconstruction is still a valid decoder.
///
/// `output()` allocates the destination image, fills it component by component
/// and hands it over. A refusal partway leaves the decoder's own coefficient
/// state untouched *if* the buffer being filled was the only thing lost —
/// nothing but an interpreter can tell that claim from a native run that
/// happens not to read a stale byte, which is why this suite is in the Miri
/// job.
#[test]
fn a_refused_progressive_output_leaves_the_decoder_usable() {
    let jpeg: Vec<u8> = progressive_fixture(None);
    let reference: Image = decompress(&jpeg).expect("unrefused reference decode");

    let mut decoder: ProgressiveDecoder = ProgressiveDecoder::new(&jpeg).expect("open progressive");
    while decoder.consume_input().expect("consume scan") {}
    assert!(decoder.input_complete());

    let (result, refusals) = with_refusals_of(PIXELS_BYTES, || decoder.output());
    let error: JpegError = result.expect_err("a refused allocation must not produce an image");
    // Naming the buffer, not just the variant: `AllocationFailed` from some
    // other call site would satisfy `matches!` while proving nothing about the
    // destination image this test is aimed at.
    assert!(
        matches!(
            &error,
            JpegError::AllocationFailed { what, bytes }
                if *what == "progressive output image" && *bytes == (SIDE * SIDE * 3) as u64
        ),
        "want the destination image refused, got {error:?}"
    );
    assert_eq!(
        refusals, 1,
        "exactly the destination image must be refused; a different count means \
         the injector caught something else"
    );

    // Same decoder, same coefficients, allocator no longer refusing.
    let image: Image = decoder.output().expect("output after a refused output");
    assert_eq!(image.data, reference.data);
}

/// The metadata half of the same question, on a different fallible call site.
///
/// A multi-chunk ICC profile is reassembled by `common::icc` into one buffer
/// sized by the *file*, not by the geometry — the amplification P4-144 was filed
/// for. Refusing it exercises a refusal that happens after the pixels are
/// already decoded and while the assembled `Image` is being built, which is a
/// different post-failure state from the one above: the coefficients are spent
/// and the component planes are reconstructed, but the reassembly runs *before*
/// the destination image is allocated (`api::progressive_output`, the
/// `try_reassemble_icc_profile` call above `assemble_ycbcr`), so the refusal
/// lands ahead of that allocation rather than at it.
#[test]
fn a_refused_icc_reassembly_leaves_the_decoder_usable() {
    let profile: Vec<u8> = icc_profile();
    let jpeg: Vec<u8> = progressive_fixture(Some(&profile));
    let reference: Image = decompress(&jpeg).expect("unrefused reference decode");

    let mut decoder: ProgressiveDecoder = ProgressiveDecoder::new(&jpeg).expect("open progressive");
    while decoder.consume_input().expect("consume scan") {}

    let (result, refusals) = with_refusals_of(ICC_BYTES, || decoder.output());
    let error: JpegError = result.expect_err("a refused profile must not produce an image");
    assert!(
        matches!(
            &error,
            JpegError::AllocationFailed { what, bytes }
                if *what == "ICC profile" && *bytes == ICC_BYTES as u64
        ),
        "want the ICC reassembly refused, got {error:?}"
    );
    assert_eq!(refusals, 1, "exactly the profile buffer must be refused");

    let image: Image = decoder.output().expect("output after a refused reassembly");
    assert_eq!(image.data, reference.data);
    assert_eq!(
        image.icc_profile.as_deref(),
        Some(profile.as_slice()),
        "the profile must survive its own refused reassembly"
    );
}

/// The progressive encoder writes down the codes of a scan before it knows their
/// Huffman table. If the list of codes cannot grow, it reads the scan twice, as
/// `cjpeg` does, and the file stays the same. Without a list there is no file.
#[test]
fn a_refused_list_of_codes_costs_time_or_the_file() {
    // 17 x 17 blocks. All scans need less than half of what the list may hold,
    // but for the last AC scan, which has 26 codes in each block.
    const BLOCKS: usize = 17 * 17;
    const LONGEST_LIST: usize = 128 * BLOCKS;
    let jpeg: Vec<u8> = Encoder::new(&[128; 131 * 133], 131, 133, PixelFormat::Grayscale)
        .encode()
        .expect("baseline encode");
    let mut coefficients: JpegCoefficients = read_coefficients(&jpeg).expect("read it");
    let blocks: &mut [[i16; 64]] = &mut coefficients.components[0].blocks;
    assert_eq!(blocks.len(), BLOCKS);
    for (number, block) in blocks.iter_mut().enumerate() {
        for at in 0..25 {
            block[1 + (number + 2 * at) % 62] = if (number + at) % 3 == 0 { -1 } else { 1 };
        }
    }
    let write = || write_coefficients_progressive(&coefficients, None);
    let reference: Vec<u8> = write().expect("unrefused reference encode");

    let (result, refusals) = with_refusals_of(LONGEST_LIST, write);
    assert!(result.expect("a list that stays short is enough") == reference);
    assert!(refusals > 1, "the list must be too short in both passes");

    let (result, refusals) = with_refusals_of(LONGEST_LIST / 2, write);
    let error: JpegError = result.expect_err("there is no list at all");
    assert!(
        matches!(
            &error,
            JpegError::AllocationFailed { what, bytes }
                if *what == "codes of a progressive scan" && *bytes == LONGEST_LIST as u64 / 2
        ),
        "want the list refused, got {error:?}"
    );
    assert_eq!(refusals, 1, "exactly the first list must be refused");
    assert!(write().expect("encode after a refused encode") == reference);
}

/// The contract for the *primary* decode entry point (P4-209, #632).
///
/// `decompress` allocates its destination in `take_out_buf`
/// (`decode/pipeline_impl/output.rs`), sized by the SOF. Until P4-209 that was
/// `vec![0u8; size]`, so an allocator refusal aborted the process instead of
/// reporting [`JpegError::AllocationFailed`] — the uncatchable denial of service
/// P4-136 criterion 4 and P4-144 had already removed from the progressive,
/// arithmetic, ICC and marker paths, still live on the API almost every caller
/// uses. This test was committed `#[ignore]`d with the harness (P4-141) and
/// aborted with `SIGABRT` when run; it now passes. The site was
/// `try_filled_vec`, and since P4-228 it is `try_zeroed_bytes` (`alloc_zeroed`).
///
/// The fixture is 4:2:0, which takes the iMCU-strip baseline path (merged
/// upsampling is off by default), so the refused buffer is the caller-visible
/// destination itself and nothing else in the decode is that size.
#[test]
fn the_mainline_decode_reports_refusal_instead_of_aborting() {
    let side: usize = MAINLINE_SIDE;
    let jpeg: Vec<u8> = compress(
        &gradient_rgb(side, side),
        side,
        side,
        PixelFormat::Rgb,
        75,
        Subsampling::S420,
    )
    .expect("baseline encode");
    let reference: Image = decompress(&jpeg).expect("unrefused reference decode");

    // The destination is `width * height * 3` = 12288 bytes for this fixture.
    let (result, refusals) = with_refusals_of(side * side * 3, || decompress(&jpeg));
    let error: JpegError = result.expect_err("a refused allocation must not decode");
    assert!(
        matches!(
            &error,
            JpegError::AllocationFailed { what, bytes }
                if *what == "decode output buffer" && *bytes == (side * side * 3) as u64
        ),
        "want the destination refused, got {error:?}"
    );
    assert_eq!(refusals, 1, "exactly the destination must be refused");

    let again: Image = decompress(&jpeg).expect("decode after a refused decode");
    assert_eq!(again.data, reference.data);
}

/// Run one configured decode three times on the *same* [`Decoder`]: unrefused
/// for a reference, refused at exactly `refuse_bytes`, and unrefused again.
/// Returns the refused call's error and refusal count after asserting that the
/// third decode reproduces the first byte for byte.
///
/// The reference is our own decoder: what this suite checks is that a refusal
/// changes nothing about the next decode, not pixel parity, which the C
/// cross-validation suites own for these same paths.
fn refuse_once_on(decoder: &Decoder<'_>, refuse_bytes: usize) -> (JpegError, usize) {
    let reference: Image = decoder.decode_image().expect("unrefused reference decode");
    let (result, refusals) = with_refusals_of(refuse_bytes, || decoder.decode_image());
    let error: JpegError = result.expect_err("a refused allocation must not decode");
    let again: Image = decoder
        .decode_image()
        .expect("decode after a refused decode");
    assert_eq!(again.width, reference.width);
    assert_eq!(again.height, reference.height);
    assert_eq!(again.data, reference.data);
    (error, refusals)
}

/// Fixture for the merged-upsampling case: 4:2:0, and neither side a multiple
/// of the 16-pixel MCU, so the merged RGB buffer (`56 * 40 * 3` = 6720 bytes)
/// is a size no plane (`64 * 48` luma, `32 * 24` chroma) or row scratch in the
/// same decode shares.
const MERGED_WIDTH: usize = 56;
const MERGED_HEIGHT: usize = 40;

/// Issue #632 (and P4-218): the merged destination and its scratch rows are
/// refused recoverably on both the sequential strip path (`strip_output.rs`,
/// which claims the "decode output buffer") and the whole-frame path
/// (`output.rs`, reached here by a progressive 4:2:0 file). Before P4-209 the
/// latter bypassed the mainline allocator and died with `SIGABRT` (6720
/// bytes).
#[test]
fn a_refused_merged_upsample_buffer_reports_instead_of_aborting() {
    let pixels: Vec<u8> = gradient_rgb(MERGED_WIDTH, MERGED_HEIGHT);
    let bytes: usize = MERGED_WIDTH * MERGED_HEIGHT * 3;

    // 1. Sequential baseline merged path (`strip_output.rs` -> `take_out_buf`).
    let baseline_jpeg: Vec<u8> = compress(
        &pixels,
        MERGED_WIDTH,
        MERGED_HEIGHT,
        PixelFormat::Rgb,
        75,
        Subsampling::S420,
    )
    .expect("baseline encode");
    let mut baseline_decoder: Decoder<'_> = Decoder::new(&baseline_jpeg).expect("parse headers");
    baseline_decoder.set_merged_upsample(true);

    let (error, refusals) = refuse_once_on(&baseline_decoder, bytes);
    assert!(
        matches!(
            &error,
            JpegError::AllocationFailed { what, bytes: refused }
                if *what == "decode output buffer" && *refused == bytes as u64
        ),
        "want the baseline merged output buffer refused, got {error:?}"
    );
    assert_eq!(
        refusals, 1,
        "exactly the baseline merged buffer must be refused"
    );

    // Packing RGB565 needs just two RGB rows, on both paths.
    let refused_rows = |decoder: &Decoder<'_>| {
        let (error, refusals) = refuse_once_on(decoder, MERGED_WIDTH * 3 * 2);
        assert!(
            matches!(
                &error,
                JpegError::AllocationFailed { what: "merged RGB565 source rows", bytes }
                    if *bytes == (MERGED_WIDTH * 3 * 2) as u64
            ),
            "{error:?}"
        );
        assert_eq!(refusals, 1);
    };
    baseline_decoder.set_output_format(PixelFormat::Rgb565);
    refused_rows(&baseline_decoder);

    // 2. Progressive merged path (`output.rs` fallback -> `"merged upsample RGB buffer"`).
    let progressive_jpeg: Vec<u8> =
        Encoder::new(&pixels, MERGED_WIDTH, MERGED_HEIGHT, PixelFormat::Rgb)
            .quality(75)
            .subsampling(Subsampling::S420)
            .progressive(true)
            .encode()
            .expect("progressive encode");
    let mut progressive_decoder: Decoder<'_> =
        Decoder::new(&progressive_jpeg).expect("parse progressive headers");
    progressive_decoder.set_merged_upsample(true);

    let (error, refusals) = refuse_once_on(&progressive_decoder, bytes);
    assert!(
        matches!(
            &error,
            JpegError::AllocationFailed { what, bytes: refused }
                if *what == "merged upsample RGB buffer" && *refused == bytes as u64
        ),
        "want the progressive merged RGB buffer refused, got {error:?}"
    );
    assert_eq!(refusals, 1, "exactly the merged RGB buffer must be refused");

    progressive_decoder.set_output_format(PixelFormat::Rgb565);
    refused_rows(&progressive_decoder);

    // The cropped nearest-neighbor scratch of the whole-frame path must
    // fail recoverably as well.
    progressive_decoder.set_output_format(PixelFormat::Rgba);
    progressive_decoder.set_fast_upsample(true);
    progressive_decoder.set_crop(16, 37);
    let (error, refusals) = refuse_once_on(&progressive_decoder, 38);
    assert!(
        matches!(
            &error,
            JpegError::AllocationFailed {
                what: "nearest chroma row",
                bytes: 38
            }
        ),
        "{error:?}"
    );
    assert_eq!(refusals, 1);
}

/// A 50×30 grayscale SOF3 image has a 1500-byte output and two
/// 100-byte prediction rows. P4-209 formerly used a 3000-byte plane.
const LOSSLESS_WIDTH: usize = 50;
const LOSSLESS_HEIGHT: usize = 30;

#[test]
fn a_refused_lossless_buffer_reports_instead_of_aborting() {
    let pixels: Vec<u8> = (0..LOSSLESS_WIDTH * LOSSLESS_HEIGHT)
        .map(|i| ((i * 7) % 251) as u8)
        .collect();
    let jpeg: Vec<u8> = Encoder::new(
        &pixels,
        LOSSLESS_WIDTH,
        LOSSLESS_HEIGHT,
        PixelFormat::Grayscale,
    )
    .lossless(true)
    .encode()
    .expect("lossless encode");
    let decoder: Decoder<'_> = Decoder::new(&jpeg).expect("parse headers");

    for (bytes, storage) in [
        (LOSSLESS_WIDTH * 2, "lossless previous row"),
        (LOSSLESS_WIDTH * LOSSLESS_HEIGHT, "lossless output"),
    ] {
        let (error, refusals) = refuse_once_on(&decoder, bytes);
        assert!(
            matches!(
                &error,
                JpegError::AllocationFailed { what, bytes: refused }
                    if *what == storage && *refused == bytes as u64
            ),
            "want {storage} refused, got {error:?}"
        );
        assert_eq!(refusals, 1, "only {storage} must be refused");
    }

    // And the lossless round trip is still exact after the refusal.
    let image: Image = decoder.decode_image().expect("decode after refusal");
    assert_eq!(image.data, pixels);
}

/// Vertical-crop window for the cropped case on the 64x64 mainline fixture: 20
/// rows of RGB, `20 * 64 * 3` = 3840 bytes, against a 9216-byte staged decode
/// (rows 0..48, the extended MCU range), a 4096-byte luma plane and 1024-byte
/// chroma planes.
const CROP_Y: usize = 8;
const CROP_HEIGHT: usize = 20;

/// Issue #632: a vertical crop decodes into a staging buffer and then copies
/// the requested rows out (`decode_image_with_sink`). That copy was
/// `image.data[start..end].to_vec()` — a third input-sized site, reached only
/// through `Decoder::set_crop_y` / `set_crop_region`. Before P4-209 this test
/// died with `SIGABRT` (`memory allocation of 3840 bytes failed`).
#[test]
fn a_refused_vertical_crop_copy_reports_instead_of_aborting() {
    let side: usize = MAINLINE_SIDE;
    let jpeg: Vec<u8> = compress(
        &gradient_rgb(side, side),
        side,
        side,
        PixelFormat::Rgb,
        75,
        Subsampling::S420,
    )
    .expect("baseline encode");
    let mut decoder: Decoder<'_> = Decoder::new(&jpeg).expect("parse headers");
    decoder.set_crop_y(CROP_Y, CROP_HEIGHT);

    let bytes: usize = CROP_HEIGHT * side * 3;
    let (error, refusals) = refuse_once_on(&decoder, bytes);
    assert!(
        matches!(
            &error,
            JpegError::AllocationFailed { what, bytes: refused }
                if *what == "vertically cropped output" && *refused == bytes as u64
        ),
        "want the vertical-crop copy refused, got {error:?}"
    );
    assert_eq!(refusals, 1, "exactly the cropped copy must be refused");
}

/// High-precision predictors reconstruct in the interleaved result.
/// Both callers must propagate refusal of that allocation (P4-216).
#[test]
fn a_refused_lossless_high_precision_result_is_an_error() {
    use libjpeg_turbo_rs::precision::{
        compress_16bit, decompress_16bit, decompress_lossless_arbitrary,
    };
    let pixels: Vec<u16> = (0..50 * 30).map(|i| (i * 911) as u16).collect();
    let jpeg = compress_16bit(&pixels, 50, 30, 1, 1, 0).unwrap();
    for decode in [decompress_16bit, decompress_lossless_arbitrary] {
        let (result, refusals) = with_refusals_of(3000, || decode(&jpeg));
        assert!(matches!(
            result,
            Err(JpegError::AllocationFailed {
                what: "lossless samples",
                bytes: 3000
            })
        ));
        assert_eq!(refusals, 1);
        assert_eq!(decode(&jpeg).unwrap().data, pixels);
    }
}

/// The encoder reserves one difference row and one output arena. Failure
/// of either request must drop any earlier allocation and allow a retry.
#[test]
fn a_refused_lossless_encode_buffer_is_an_error() {
    use libjpeg_turbo_rs::{compress_16bit, decompress_16bit};
    let pixels: Vec<u16> = (0..17 * 11 * 3).map(|i| (i * 739) as u16).collect();
    for (size, expected) in [
        (17 * 3 * 2, "lossless encode differences"),
        (pixels.len() * 4 + 512, "lossless encode output"),
    ] {
        let (result, refusals) =
            with_refusals_of(size, || compress_16bit(&pixels, 17, 11, 3, 6, 0));
        assert!(matches!(
            result, Err(JpegError::AllocationFailed { what, bytes }) if what == expected && bytes == size as u64
        ));
        assert_eq!(refusals, 1);
    }
    let jpeg = compress_16bit(&pixels, 17, 11, 3, 6, 0).unwrap();
    assert_eq!(decompress_16bit(&jpeg).unwrap().data, pixels);
}

/// Releasing excess capacity is optional. If a smaller allocation is
/// refused the already completed JPEG must still be returned intact.
#[test]
fn a_refused_lossless_compaction_preserves_the_finished_scan() {
    use libjpeg_turbo_rs::compress_16bit;
    let pixels = vec![32768u16; 150 * 120];
    let encode = || compress_16bit(&pixels, 150, 120, 1, 1, 0);
    let expected = encode().unwrap();
    let (result, refusals) = with_refusals_of(expected.len(), encode);
    assert_eq!(refusals, 1);
    assert_eq!(result.unwrap(), expected);
}

/// The 33x18 image has a padded 48x24 luma plane in raw mode. The
/// interleaved decoder needs just 48x8 luma samples and one 33-sample
/// expansion row per chroma component.
#[test]
fn a_refused_twelve_bit_plane_or_row_is_an_error() {
    use libjpeg_turbo_rs::precision::{compress_12bit, decompress_12bit, read_scanlines_12};
    use libjpeg_turbo_rs::raw_data_12::decompress_raw_12;
    use libjpeg_turbo_rs::Subsampling;

    let jpeg = compress_12bit(&[1273; 33 * 18 * 3], 33, 18, 3, 92, Subsampling::S422).unwrap();
    for (size, label) in [
        (768, "12-bit plane"),
        (66, "12-bit upsampling row"),
        (3564, "12-bit samples"),
    ] {
        let (result, refusals) = with_refusals_of(size, || decompress_12bit(&jpeg));
        assert!(
            matches!(
                result,
                Err(JpegError::AllocationFailed { what, bytes })
                    if what == label && bytes == size as u64
            ),
            "{label} {size}"
        );
        assert_eq!(refusals, 1);
    }
    let (raw, refusals) = with_refusals_of(2304, || decompress_raw_12(&jpeg));
    assert!(matches!(
        raw,
        Err(JpegError::AllocationFailed {
            what: "12-bit plane",
            bytes: 2304
        })
    ));
    assert_eq!(refusals, 1);

    let (row, refusals) = with_refusals_of(198, || read_scanlines_12(&jpeg, 1));
    assert!(matches!(
        row,
        Err(JpegError::AllocationFailed {
            what: "high-precision scanline",
            bytes: 198
        })
    ));
    assert_eq!(refusals, 1);

    let image = decompress_12bit(&jpeg).unwrap();
    assert_eq!(read_scanlines_12(&jpeg, 1).unwrap()[0], image.data[..99]);
    assert_eq!(decompress_raw_12(&jpeg).unwrap().planes[0].len(), 48 * 24);
}

/// A 33x34 4:2:0 frame has three columns of three iMCU rows, each with six
/// blocks. The input strip is 48x16 and each reduced plane is 24x8.
#[test]
fn a_refused_twelve_bit_encode_strip_is_an_error() {
    use libjpeg_turbo_rs::compress_12bit;
    let pixels = [1273; 33 * 34 * 3];
    let encode = || compress_12bit(&pixels, 33, 34, 3, 92, Subsampling::S420);
    for (size, label) in [
        (3 * 3 * 6 * 128, "12-bit block grid"),
        (48 * 16 * 3 * 2, "12-bit color rows"),
        (24 * 8 * 2 * 2, "12-bit sampled rows"),
    ] {
        let (result, refusals) = with_refusals_of(size, encode);
        assert!(
            matches!(result, Err(JpegError::AllocationFailed { what, bytes }) if what == label && bytes == size as u64)
        );
        assert_eq!(refusals, 1);
    }
    assert!(encode().is_ok());
}

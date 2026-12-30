//! P4-354: one destination buffer named by two transforms of a batch.
//!
//! `tj3Transform` delivers its outputs one after the other, and without
//! `TJPARAM_NOREALLOC` each delivery frees the slot's previous buffer. When two
//! slots held the same pointer, the second delivery freed a buffer the first
//! had already freed; with the flag set, the second output silently replaced
//! the first in the caller's buffer.
//!
//! Upstream refuses such a batch before its first transform since 3.2.1
//! (2fa570c5, `turbojpeg.c` `tj3Transform`): "Duplicate destination buffer".
//! The 3.2.0 this repository pins as its oracle has no such check, so there is
//! nothing to compare with here. The text of the error and the slots that do
//! not count were read from upstream's source. This library refuses a pointer
//! that is repeated in any two slots that receive output, whatever slots lie
//! between them, because it delivers each output by freeing what the slot held
//! (see `repeats_a_destination`).
//!
//! The second case is a source that is also one of the outputs. Upstream serves
//! it, because it reads the source once and before the first output; this
//! library read it again for every transform, after an earlier delivery had
//! freed or overwritten it.

use std::ffi::{c_int, c_void, CStr};

use libjpeg_turbo_rs_capi::inner::{compress, PixelFormat, Subsampling};
use libjpeg_turbo_rs_capi::legacy::tjTransform;
use libjpeg_turbo_rs_capi::transform::{
    tj3Transform, TjTransform, TJXOPT_NOOUTPUT, TJXOPT_PERFECT, TJXOP_HFLIP, TJXOP_NONE,
    TJXOP_ROT180, TJXOP_ROT90,
};
use libjpeg_turbo_rs_capi::{
    tj3Alloc, tj3Destroy, tj3Free, tj3GetErrorCode, tj3GetErrorStr, tj3Init, tj3Set, TjRegion,
};

#[path = "support/unsigned_long.rs"]
mod unsigned_long;
use unsigned_long::ULong;

const TJINIT_TRANSFORM: c_int = 2;
const TJPARAM_NOREALLOC: c_int = 2;
const TJFLAG_NOREALLOC: c_int = 1024;
const TJERR_FATAL: c_int = 1;
const DUPLICATE: &str = "tj3Transform(): Duplicate destination buffer";
/// Larger than every output here, so only the pointer check can refuse.
const ROOMY: usize = 64 * 1024;
const FILL: u8 = 0xA5;

fn source() -> Vec<u8> {
    let (width, height): (usize, usize) = (48, 32);
    let pixels: Vec<u8> = (0..width * height * 3).map(|i| (i * 7) as u8).collect();
    compress(
        &pixels,
        width,
        height,
        PixelFormat::Rgb,
        80,
        Subsampling::S444,
    )
    .expect("encode the source")
}

fn transform(op: c_int, options: c_int) -> TjTransform {
    TjTransform {
        r: TjRegion {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
        },
        op,
        options,
        data: std::ptr::null_mut(),
        custom_filter: None,
    }
}

/// A `tj3Alloc` buffer filled with [`FILL`], freed on drop.
struct Buffer(*mut u8);

impl Buffer {
    fn new() -> Self {
        let block: *mut u8 = tj3Alloc(ROOMY).cast::<u8>();
        assert!(!block.is_null(), "tj3Alloc({ROOMY})");
        // SAFETY: `block` holds `ROOMY` freshly allocated bytes.
        unsafe { std::ptr::write_bytes(block, FILL, ROOMY) };
        Self(block)
    }

    fn is_untouched(&self) -> bool {
        // SAFETY: the block is live until drop and fully initialised by `new`.
        unsafe { std::slice::from_raw_parts(self.0, ROOMY) }
            .iter()
            .all(|&byte| byte == FILL)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: allocated by `tj3Alloc` in `new`; a refused call must leave
        // ownership here, which this very free checks under a guarding
        // allocator.
        unsafe { tj3Free(self.0.cast::<c_void>()) };
    }
}

struct Handle(*mut c_void);

impl Handle {
    fn new(norealloc: bool) -> Self {
        let handle: *mut c_void = tj3Init(TJINIT_TRANSFORM);
        assert!(!handle.is_null());
        // SAFETY: a live handle.
        assert_eq!(
            unsafe { tj3Set(handle, TJPARAM_NOREALLOC, c_int::from(norealloc)) },
            0
        );
        Self(handle)
    }

    fn error(&self) -> (c_int, String) {
        // SAFETY: a live handle, whose error string lives as long as it does.
        unsafe {
            (
                tj3GetErrorCode(self.0),
                CStr::from_ptr(tj3GetErrorStr(self.0))
                    .to_string_lossy()
                    .into_owned(),
            )
        }
    }

    fn run(
        &self,
        jpeg: &[u8],
        slots: &mut [*mut u8],
        sizes: &mut [usize],
        batch: &[TjTransform],
    ) -> c_int {
        assert!(slots.len() == batch.len() && sizes.len() == batch.len());
        // SAFETY: a live handle and three arrays of `batch.len()` entries.
        unsafe {
            tj3Transform(
                self.0,
                jpeg.as_ptr(),
                jpeg.len(),
                batch.len() as c_int,
                slots.as_mut_ptr(),
                sizes.as_mut_ptr(),
                batch.as_ptr(),
            )
        }
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: created by `tj3Init` and destroyed once.
        unsafe { tj3Destroy(self.0) };
    }
}

/// One transform into a buffer of the library's own.
fn single(jpeg: &[u8], one: TjTransform) -> Vec<u8> {
    let handle: Handle = Handle::new(false);
    let (mut slot, mut size): ([*mut u8; 1], [usize; 1]) = ([std::ptr::null_mut()], [0]);
    assert_eq!(
        handle.run(jpeg, &mut slot, &mut size, &[one]),
        0,
        "{:?}",
        handle.error()
    );
    // SAFETY: the call succeeded, so the slot holds `size` bytes it allocated.
    unsafe {
        let out: Vec<u8> = std::slice::from_raw_parts(slot[0], size[0]).to_vec();
        tj3Free(slot[0].cast::<c_void>());
        out
    }
}

/// A batch that names one buffer twice is refused before the first transform:
/// nothing is written, freed, replaced or resized, whichever two slots hold the
/// pointer and whether or not the buffers may be reallocated.
#[test]
fn a_repeated_destination_is_refused_before_anything_is_written() {
    let jpeg: Vec<u8> = source();
    // Which buffer each slot names. The last two put the repeated pointer in
    // slots that do not follow each other.
    let layouts: [&[usize]; 4] = [&[0, 0], &[0, 0, 0], &[0, 1, 0], &[1, 0, 2, 1]];
    let ops: [c_int; 4] = [TJXOP_NONE, TJXOP_HFLIP, TJXOP_ROT90, TJXOP_ROT180];
    // NOREALLOC first: without the fix it ends in a failed assertion, while the
    // reallocating run ends in a double free that takes the process with it.
    for norealloc in [true, false] {
        for layout in layouts {
            let buffers: [Buffer; 3] = [Buffer::new(), Buffer::new(), Buffer::new()];
            let mut slots: Vec<*mut u8> = layout.iter().map(|&which| buffers[which].0).collect();
            let named: Vec<*mut u8> = slots.clone();
            let mut sizes: Vec<usize> = vec![ROOMY; layout.len()];
            let batch: Vec<TjTransform> = ops[..layout.len()]
                .iter()
                .map(|&op| transform(op, 0))
                .collect();

            let handle: Handle = Handle::new(norealloc);
            let rc: c_int = handle.run(&jpeg, &mut slots, &mut sizes, &batch);

            let label: String = format!("norealloc {norealloc}, layout {layout:?}");
            assert_eq!(rc, -1, "{label}: accepted");
            assert_eq!(
                handle.error(),
                (TJERR_FATAL, DUPLICATE.to_string()),
                "{label}"
            );
            assert_eq!(slots, named, "{label}: a slot was replaced");
            assert_eq!(sizes, vec![ROOMY; layout.len()], "{label}: a size changed");
            assert!(
                buffers.iter().all(Buffer::is_untouched),
                "{label}: a buffer was written"
            );
        }
    }
}

/// What upstream's check leaves alone (`turbojpeg.c`: it compares only the
/// slots that receive output, and never NULL): repeated NULL slots, which the
/// library fills with buffers of its own, a pointer shared with a
/// `TJXOPT_NOOUTPUT` slot, and a batch of one.
#[test]
fn slots_that_share_no_output_buffer_are_still_served() {
    let jpeg: Vec<u8> = source();
    let expected: [Vec<u8>; 2] = [
        single(&jpeg, transform(TJXOP_NONE, 0)),
        single(&jpeg, transform(TJXOP_HFLIP, 0)),
    ];

    let handle: Handle = Handle::new(false);
    let mut slots: [*mut u8; 2] = [std::ptr::null_mut(); 2];
    let mut sizes: [usize; 2] = [0; 2];
    let batch: [TjTransform; 2] = [transform(TJXOP_NONE, 0), transform(TJXOP_HFLIP, 0)];
    assert_eq!(
        handle.run(&jpeg, &mut slots, &mut sizes, &batch),
        0,
        "two NULL slots: {:?}",
        handle.error()
    );
    for (i, want) in expected.iter().enumerate() {
        // SAFETY: the call succeeded, so each slot holds `sizes[i]` bytes.
        let got: &[u8] = unsafe { std::slice::from_raw_parts(slots[i], sizes[i]) };
        assert_eq!(got, want.as_slice(), "NULL slot {i}");
    }
    for slot in slots {
        // SAFETY: allocated by the call above.
        unsafe { tj3Free(slot.cast::<c_void>()) };
    }

    for norealloc in [true, false] {
        let handle: Handle = Handle::new(norealloc);
        let shared: *mut u8 = tj3Alloc(ROOMY).cast::<u8>();
        assert!(!shared.is_null());
        let mut slots: [*mut u8; 2] = [shared, shared];
        let mut sizes: [usize; 2] = [ROOMY; 2];
        let batch: [TjTransform; 2] = [
            transform(TJXOP_ROT90, TJXOPT_NOOUTPUT),
            transform(TJXOP_HFLIP, 0),
        ];
        assert_eq!(
            handle.run(&jpeg, &mut slots, &mut sizes, &batch),
            0,
            "norealloc {norealloc}, shared with a NOOUTPUT slot: {:?}",
            handle.error()
        );
        // SAFETY: the call succeeded, so slot 1 holds `sizes[1]` bytes.
        let got: &[u8] = unsafe { std::slice::from_raw_parts(slots[1], sizes[1]) };
        assert_eq!(got, expected[1].as_slice(), "norealloc {norealloc}");
        // SAFETY: slot 1 is `shared` itself under NOREALLOC and its
        // replacement otherwise; slot 0 owns nothing either way.
        unsafe { tj3Free(slots[1].cast::<c_void>()) };
    }
}

/// Every transform is applied to the source, also when the source is one of
/// the outputs, whichever slot holds it. Stock 3.2.0 and a09e1684 give the same
/// result for a C program that does this.
#[test]
fn a_source_that_is_also_an_output_is_read_for_every_transform() {
    let jpeg: Vec<u8> = source();
    // The first transform has no output, so its slot is NULL and the first
    // buffer is not in the first slot.
    let ops: [c_int; 4] = [TJXOP_NONE, TJXOP_HFLIP, TJXOP_ROT90, TJXOP_ROT180];
    let batch: Vec<TjTransform> = ops
        .iter()
        .enumerate()
        .map(|(i, &op)| transform(op, if i == 0 { TJXOPT_NOOUTPUT } else { 0 }))
        .collect();
    let expected: Vec<Vec<u8>> = ops
        .iter()
        .map(|&op| single(&jpeg, transform(op, 0)))
        .collect();
    // NOREALLOC first, as above: there the second transform read the first
    // one's output, a valid JPEG; the reallocating run read freed memory.
    for norealloc in [true, false] {
        for source_slot in 1..batch.len() {
            let mut slots: Vec<*mut u8> = vec![std::ptr::null_mut(); batch.len()];
            for slot in &mut slots[1..] {
                *slot = tj3Alloc(ROOMY).cast::<u8>();
                assert!(!slot.is_null());
            }
            let mut sizes: Vec<usize> = vec![ROOMY; batch.len()];
            let handle: Handle = Handle::new(norealloc);
            // SAFETY: the source slot holds `ROOMY` bytes, more than the JPEG.
            // The call gets raw pointers, since it may write to its source.
            let rc: c_int = unsafe {
                std::ptr::copy_nonoverlapping(jpeg.as_ptr(), slots[source_slot], jpeg.len());
                tj3Transform(
                    handle.0,
                    slots[source_slot],
                    jpeg.len(),
                    batch.len() as c_int,
                    slots.as_mut_ptr(),
                    sizes.as_mut_ptr(),
                    batch.as_ptr(),
                )
            };
            let label: String = format!("norealloc {norealloc}, source in slot {source_slot}");
            assert_eq!(rc, 0, "{label}: {:?}", handle.error());
            for i in 1..batch.len() {
                // SAFETY: the call succeeded, so each slot holds `sizes[i]` bytes.
                let got: &[u8] = unsafe { std::slice::from_raw_parts(slots[i], sizes[i]) };
                assert!(got == expected[i].as_slice(), "{label}: output {i}");
                // SAFETY: the caller's own block under NOREALLOC, otherwise the
                // one that replaced it.
                unsafe { tj3Free(slots[i].cast::<c_void>()) };
            }
        }
    }
}

/// The refusals upstream makes from the header come first, as in its body: a
/// transform that is not perfect is reported as such.
#[test]
fn an_imperfect_transform_is_reported_before_the_repeated_buffer() {
    let pixels: Vec<u8> = vec![90; 33 * 17 * 3];
    let jpeg: Vec<u8> = compress(&pixels, 33, 17, PixelFormat::Rgb, 80, Subsampling::S444)
        .expect("encode the source");
    let buffer: Buffer = Buffer::new();
    let handle: Handle = Handle::new(true);
    let mut slots: [*mut u8; 2] = [buffer.0; 2];
    let mut sizes: [usize; 2] = [ROOMY; 2];
    let batch: [TjTransform; 2] = [
        transform(TJXOP_NONE, 0),
        transform(TJXOP_HFLIP, TJXOPT_PERFECT),
    ];
    assert_eq!(handle.run(&jpeg, &mut slots, &mut sizes, &batch), -1);
    assert!(
        handle.error().1.ends_with("Transform is not perfect"),
        "{:?}",
        handle.error()
    );
    assert!(buffer.is_untouched());
}

/// `tjTransform` reaches the same check with the caller's own pointers, with
/// and without `TJFLAG_NOREALLOC`.
#[test]
fn the_legacy_entry_point_refuses_a_repeated_destination_too() {
    let jpeg: Vec<u8> = source();
    for flags in [TJFLAG_NOREALLOC, 0] {
        let buffer: Buffer = Buffer::new();
        let handle: Handle = Handle::new(false);
        let mut slots: [*mut u8; 2] = [buffer.0; 2];
        let mut sizes: [ULong; 2] = [ROOMY as ULong; 2];
        let batch: [TjTransform; 2] = [transform(TJXOP_NONE, 0), transform(TJXOP_HFLIP, 0)];
        // SAFETY: a live handle and three arrays of two entries.
        let rc: c_int = unsafe {
            tjTransform(
                handle.0,
                jpeg.as_ptr(),
                jpeg.len() as ULong,
                2,
                slots.as_mut_ptr(),
                sizes.as_mut_ptr(),
                batch.as_ptr(),
                flags,
            )
        };
        assert_eq!(rc, -1, "flags {flags}: accepted");
        assert_eq!(
            handle.error(),
            (TJERR_FATAL, DUPLICATE.to_string()),
            "flags {flags}"
        );
        assert_eq!(slots, [buffer.0; 2], "flags {flags}: a slot was replaced");
        assert!(
            buffer.is_untouched(),
            "flags {flags}: the buffer was written"
        );
    }
}

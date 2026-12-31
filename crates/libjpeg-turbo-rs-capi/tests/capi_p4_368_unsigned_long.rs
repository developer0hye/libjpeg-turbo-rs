//! P4-368: the TurboJPEG functions before version 3 take and return
//! `unsigned long`, which has 32 bits on 64-bit Windows.
//!
//! They were written with `usize`. There each call wrote eight bytes to a slot
//! of four, and took the four bytes behind a slot for the upper half of a
//! buffer's size.
//!
//! The functions are declared here as `turbojpeg.h` declares them, so the tests
//! call them as a C program does. Where `unsigned long` is as wide as a pointer
//! they pass before and after the repair. On Windows, and under Miri for it,
//! they do not.

use std::ffi::{c_int, c_uchar, c_ulong, c_void};
use std::ptr::null_mut;

use libjpeg_turbo_rs_capi::{
    tj3Alloc, tj3Free, tj3JPEGBufSize, tjDestroy, tjInitTransform, TjTransform,
};

extern "C" {
    fn tjCompress2(
        handle: *mut c_void,
        src_buf: *const c_uchar,
        width: c_int,
        pitch: c_int,
        height: c_int,
        pixel_format: c_int,
        jpeg_buf: *mut *mut c_uchar,
        jpeg_size: *mut c_ulong,
        jpeg_subsamp: c_int,
        jpeg_qual: c_int,
        flags: c_int,
    ) -> c_int;
    fn tjDecompressHeader3(
        handle: *mut c_void,
        jpeg_buf: *const c_uchar,
        jpeg_size: c_ulong,
        width: *mut c_int,
        height: *mut c_int,
        jpeg_subsamp: *mut c_int,
        jpeg_colorspace: *mut c_int,
    ) -> c_int;
    fn tjDecompress2(
        handle: *mut c_void,
        jpeg_buf: *const c_uchar,
        jpeg_size: c_ulong,
        dst_buf: *mut c_uchar,
        width: c_int,
        pitch: c_int,
        height: c_int,
        pixel_format: c_int,
        flags: c_int,
    ) -> c_int;
    fn tjTransform(
        handle: *mut c_void,
        jpeg_buf: *const c_uchar,
        jpeg_size: c_ulong,
        n: c_int,
        dst_bufs: *mut *mut c_uchar,
        dst_sizes: *mut c_ulong,
        transforms: *const TjTransform,
        flags: c_int,
    ) -> c_int;
    fn tjBufSize(width: c_int, height: c_int, jpeg_subsamp: c_int) -> c_ulong;
    fn TJBUFSIZE(width: c_int, height: c_int) -> c_ulong;
    fn tjBufSizeYUV(width: c_int, height: c_int, subsamp: c_int) -> c_ulong;
    fn tjBufSizeYUV2(width: c_int, align: c_int, height: c_int, subsamp: c_int) -> c_ulong;
    fn TJBUFSIZEYUV(width: c_int, height: c_int, subsamp: c_int) -> c_ulong;
    fn tjPlaneSizeYUV(
        component_id: c_int,
        width: c_int,
        stride: c_int,
        height: c_int,
        subsamp: c_int,
    ) -> c_ulong;
}

const TJPF_GRAY: c_int = 6;
const TJSAMP_444: c_int = 0;
const TJSAMP_GRAY: c_int = 3;
const TJFLAG_NOREALLOC: c_int = 1024;
const TJXOPT_NOOUTPUT: c_int = 16;

const SIDE: usize = 16;

/// What lies behind each slot, and must still lie there after a call.
const BEHIND: u32 = 0xA5A5_A5A5;

/// A size slot with a neighbour, as a compiler may lay out two variables.
#[repr(C)]
struct Slot {
    size: c_ulong,
    behind: u32,
}

impl Slot {
    fn new(size: usize) -> Slot {
        Slot {
            size: size as c_ulong,
            behind: BEHIND,
        }
    }
}

fn compress(handle: *mut c_void, buffer: &mut *mut u8, slot: &mut Slot, flags: c_int) -> c_int {
    let samples: Vec<u8> = (0..SIDE * SIDE).map(|i: usize| (i * 7) as u8).collect();
    let side: c_int = SIDE as c_int;
    // SAFETY: `samples` holds `side` rows of `side` gray samples. `buffer` is
    // NULL or has the bytes that `slot` says.
    unsafe {
        tjCompress2(
            handle,
            samples.as_ptr(),
            side,
            0,
            side,
            TJPF_GRAY,
            buffer,
            &mut slot.size,
            TJSAMP_GRAY,
            75,
            flags,
        )
    }
}

/// A buffer that is too small is replaced, whatever lies behind its size.
#[test]
fn compressing_touches_nothing_behind_the_slot() {
    let handle: *mut c_void = tjInitTransform();
    let worst: usize = tj3JPEGBufSize(SIDE as c_int, SIDE as c_int, TJSAMP_GRAY);
    // SAFETY: the handle is live until `tjDestroy`. Each buffer comes from the
    // library or from `tj3Alloc`, and its slot says how large it is.
    unsafe {
        let (mut buffer, mut slot): (*mut u8, Slot) = (null_mut(), Slot::new(0));
        assert_eq!(compress(handle, &mut buffer, &mut slot, 0), 0);
        let length: usize = slot.size as usize;
        assert!((1..=worst).contains(&length), "{length} bytes");
        assert_eq!(slot.behind, BEHIND, "a new buffer");
        tj3Free(buffer.cast());

        let small: *mut u8 = tj3Alloc(8).cast();
        let (mut buffer, mut slot): (*mut u8, Slot) = (small, Slot::new(8));
        assert_eq!(compress(handle, &mut buffer, &mut slot, 0), 0);
        assert_eq!(slot.size as usize, length);
        assert_eq!(slot.behind, BEHIND, "a buffer that was too small");
        assert_eq!(std::slice::from_raw_parts(buffer, 2), [0xFF, 0xD8]);
        tj3Free(buffer.cast());

        // As large as `tjBufSize` says, with a slot that says nothing.
        let mut own: Vec<u8> = vec![0; worst];
        let (mut buffer, mut slot): (*mut u8, Slot) = (own.as_mut_ptr(), Slot::new(0));
        assert_eq!(
            compress(handle, &mut buffer, &mut slot, TJFLAG_NOREALLOC),
            0
        );
        assert_eq!(buffer, own.as_mut_ptr());
        assert_eq!(slot.size as usize, length);
        assert_eq!(slot.behind, BEHIND, "a buffer that stays");
        assert_eq!(tjDestroy(handle), 0);
    }
}

/// The slots of three outputs lie side by side, so each write must stay in its
/// own. One buffer is NULL, one large enough and one too small.
#[test]
fn transforming_fills_an_array_of_slots() {
    let handle: *mut c_void = tjInitTransform();
    // SAFETY: as above. `TjTransform` is plain data, and all zeros is the
    // transform that changes nothing.
    unsafe {
        let (mut jpeg, mut slot): (*mut u8, Slot) = (null_mut(), Slot::new(0));
        assert_eq!(compress(handle, &mut jpeg, &mut slot, 0), 0);
        let length: usize = slot.size as usize;
        let transforms: [TjTransform; 3] = std::mem::zeroed();

        let large: *mut u8 = tj3Alloc(length).cast();
        let mut buffers: [*mut u8; 3] = [null_mut(), large, tj3Alloc(8).cast()];
        let mut slots: [c_ulong; 4] = [0, length as c_ulong, 8, 0x5A5A_5A5A];
        let rc: c_int = tjTransform(
            handle,
            jpeg,
            slot.size,
            3,
            buffers.as_mut_ptr(),
            slots.as_mut_ptr(),
            transforms.as_ptr(),
            0,
        );
        assert_eq!(rc, 0);
        assert_eq!(slots, [slot.size, slot.size, slot.size, 0x5A5A_5A5A]);
        assert_eq!(buffers[1], large, "the output fits");
        let original: &[u8] = std::slice::from_raw_parts(jpeg, length);
        for buffer in buffers {
            assert_eq!(std::slice::from_raw_parts(buffer, length), original);
            tj3Free(buffer.cast());
        }

        // The worst case that `tjBufSize` gives, and slots that say nothing.
        let worst: usize = tj3JPEGBufSize(SIDE as c_int, SIDE as c_int, TJSAMP_GRAY);
        let mut own: [Vec<u8>; 2] = [vec![0; worst], vec![0; worst]];
        let mut buffers: [*mut u8; 2] = [own[0].as_mut_ptr(), own[1].as_mut_ptr()];
        let mut slots: [c_ulong; 3] = [0, 0, 0x5A5A_5A5A];
        let rc: c_int = tjTransform(
            handle,
            jpeg,
            slot.size,
            2,
            buffers.as_mut_ptr(),
            slots.as_mut_ptr(),
            transforms.as_ptr(),
            TJFLAG_NOREALLOC,
        );
        assert_eq!(rc, 0);
        assert!(slots[..2].iter().all(|size: &c_ulong| *size > 0));
        assert_eq!(slots[2], 0x5A5A_5A5A);
        tj3Free(jpeg.cast());
        assert_eq!(tjDestroy(handle), 0);
    }
}

/// The slot of a NULL buffer that gets no output keeps what it held, as with
/// upstream, which copies it into its own array and back.
#[test]
fn a_transform_without_an_output_leaves_its_slot() {
    let handle: *mut c_void = tjInitTransform();
    // SAFETY: as above.
    unsafe {
        let (mut jpeg, mut slot): (*mut u8, Slot) = (null_mut(), Slot::new(0));
        assert_eq!(compress(handle, &mut jpeg, &mut slot, 0), 0);
        let mut transforms: [TjTransform; 2] = std::mem::zeroed();
        transforms[0].options = TJXOPT_NOOUTPUT;
        for (second, outputs) in [(0, 1), (99, 0)] {
            transforms[1].op = second;
            let mut buffers: [*mut u8; 2] = [null_mut(); 2];
            let mut slots: [c_ulong; 3] = [1234, 5678, 0x5A5A_5A5A];
            let rc: c_int = tjTransform(
                handle,
                jpeg,
                slot.size,
                2,
                buffers.as_mut_ptr(),
                slots.as_mut_ptr(),
                transforms.as_ptr(),
                0,
            );
            assert_eq!(rc, outputs - 1, "operation {second}");
            let expected: c_ulong = if outputs == 1 { slot.size } else { 5678 };
            assert_eq!(slots, [1234, expected, 0x5A5A_5A5A], "operation {second}");
            assert!(buffers[0].is_null());
            assert_eq!(buffers[1].is_null(), outputs == 0);
            tj3Free(buffers[1].cast());
        }
        tj3Free(jpeg.cast());
        assert_eq!(tjDestroy(handle), 0);
    }
}

/// The length of a file that comes in as a value.
#[test]
fn decompressing_takes_the_length_as_a_value() {
    let handle: *mut c_void = tjInitTransform();
    // SAFETY: as above. `pixels` has room for the image.
    unsafe {
        let (mut jpeg, mut slot): (*mut u8, Slot) = (null_mut(), Slot::new(0));
        assert_eq!(compress(handle, &mut jpeg, &mut slot, 0), 0);
        let (mut width, mut height, mut subsamp, mut colorspace) = (0, 0, 0, 0);
        let rc: c_int = tjDecompressHeader3(
            handle,
            jpeg,
            slot.size,
            &mut width,
            &mut height,
            &mut subsamp,
            &mut colorspace,
        );
        assert_eq!(rc, 0);
        assert_eq!((width, height), (SIDE as c_int, SIDE as c_int));
        let mut pixels: Vec<u8> = vec![0; SIDE * SIDE];
        let rc: c_int = tjDecompress2(
            handle,
            jpeg,
            slot.size,
            pixels.as_mut_ptr(),
            0,
            0,
            0,
            TJPF_GRAY,
            0,
        );
        assert_eq!(rc, 0);
        assert!(pixels.iter().any(|sample: &u8| *sample != 0));
        tj3Free(jpeg.cast());
        assert_eq!(tjDestroy(handle), 0);
    }
}

/// `(unsigned long)-1` stands for an error and for a size that the type cannot
/// hold (`turbojpeg.c:982-985`, `:1020-1023`, `:1050-1053`, `:1099-1102`).
/// Cut off, such a size would be that of a buffer far too small.
#[test]
fn a_size_that_does_not_fit_is_an_error() {
    // The largest image needs more than 4 GiB in each of these.
    const LARGE: c_int = 65_500;
    let expected = |size: u64| -> c_ulong { c_ulong::try_from(size).unwrap_or(c_ulong::MAX) };
    let padded: u64 = u64::from(LARGE as u32).next_multiple_of(16);
    let (blocks, side): (u64, u64) = (
        u64::from(LARGE as u32).next_multiple_of(8),
        u64::from(LARGE as u32),
    );
    // SAFETY: these functions only compute.
    unsafe {
        assert_eq!(tjBufSize(16, 16, TJSAMP_GRAY), 16 * 16 * 2 + 2048);
        assert_eq!(tjBufSizeYUV(16, 16, TJSAMP_444), 3 * 16 * 16);
        for error in [
            tjBufSize(0, 16, TJSAMP_444),
            TJBUFSIZE(16, 0),
            tjBufSizeYUV(0, 16, TJSAMP_444),
            tjBufSizeYUV2(16, 3, 16, TJSAMP_444),
            TJBUFSIZEYUV(16, 0, TJSAMP_444),
            tjPlaneSizeYUV(3, 16, 0, 16, TJSAMP_444),
        ] {
            assert_eq!(error, c_ulong::MAX);
        }
        if usize::BITS == 64 {
            assert_eq!(
                tjBufSize(LARGE, LARGE, TJSAMP_444),
                expected(blocks * blocks * 6 + 2048)
            );
            assert_eq!(
                TJBUFSIZE(LARGE, LARGE),
                expected(padded * padded * 6 + 2048)
            );
            let yuv: c_ulong = expected(3 * side * side);
            assert_eq!(tjBufSizeYUV2(LARGE, 1, LARGE, TJSAMP_444), yuv);
            assert_eq!(
                tjBufSizeYUV(LARGE, LARGE, TJSAMP_444),
                yuv,
                "65,500 is a multiple of 4"
            );
            assert_eq!(TJBUFSIZEYUV(LARGE, LARGE, TJSAMP_444), yuv);
            assert_eq!(
                tjPlaneSizeYUV(0, LARGE, 70_000, LARGE, TJSAMP_444),
                expected(70_000 * (side - 1) + side)
            );
        }
    }
}

//! P4-184, its planar half: a stride shorter than its plane is refused by
//! `tj3EncodeYUVPlanes8`, `tj3CompressFromYUVPlanes8` and
//! `tj3DecodeYUVPlanes8`, as P4-234 made `tj3DecompressToYUVPlanes8` do.
//!
//! Upstream refuses it in all four (`turbojpeg.c:1377`, `:1676`, `:2254`,
//! `:2654`, since 3.2.0): `strides[i] != 0 && strides[i] < pw[i]`. The three
//! functions here took a negative stride for the plane's width. Upstream's
//! `tj3YUVPlaneSize` sizes a plane from the absolute value, so the encoder
//! wrote past a plane that was sized for a stride of -1, and the other two
//! read past it. A short positive stride made the rows overlap.
//!
//! The oracle's 3.1.4.1 leg accepts such strides, so there is nothing to
//! compare with on every leg. A C program ran a matrix of samplings, sizes,
//! formats and strides against 3.2.0 and a09e1684 (P4-184's 2026-12-30 note).

use std::ffi::{c_int, c_void, CStr};

use libjpeg_turbo_rs_capi::{
    tj3CompressFromYUVPlanes8, tj3DecodeYUVPlanes8, tj3Destroy, tj3EncodeYUVPlanes8, tj3Free,
    tj3GetErrorStr, tj3Init, tj3Set, tj3YUVPlaneHeight, tj3YUVPlaneWidth,
};

const TJINIT_COMPRESS: c_int = 0;
const TJINIT_DECOMPRESS: c_int = 1;
const TJPARAM_QUALITY: c_int = 3;
const TJPARAM_SUBSAMP: c_int = 4;
const TJSAMP_GRAY: c_int = 3;
const TJPF_RGB: c_int = 0;
/// The samplings of the planar functions here: 4:4:4 to 4:4:1.
const SAMPLINGS: std::ops::RangeInclusive<c_int> = 0..=6;
/// A size that no sampling divides, and one that every sampling does.
/// `tj3CompressFromYUVPlanes8` takes only the second (P4-167).
const SIZES: [(c_int, c_int); 2] = [(35, 19), (32, 16)];
const FILL: u8 = 0xA5;
const REFUSED: &str = "Invalid argument (stride smaller than the plane width)";

struct Handle(*mut c_void);

impl Handle {
    fn new(init: c_int, subsamp: c_int) -> Self {
        let handle: *mut c_void = tj3Init(init);
        assert!(!handle.is_null());
        // SAFETY: a live handle.
        unsafe {
            assert_eq!(tj3Set(handle, TJPARAM_SUBSAMP, subsamp), 0);
            if init == TJINIT_COMPRESS {
                assert_eq!(tj3Set(handle, TJPARAM_QUALITY, 90), 0);
            }
        }
        Self(handle)
    }

    fn error(&self) -> String {
        // SAFETY: a live handle, whose error string lives as long as it does.
        unsafe { CStr::from_ptr(tj3GetErrorStr(self.0)) }
            .to_string_lossy()
            .into_owned()
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: created by `tj3Init` and destroyed once.
        unsafe { tj3Destroy(self.0) };
    }
}

/// The width and height of each plane.
fn planes_of(width: c_int, height: c_int, subsamp: c_int) -> Vec<(c_int, c_int)> {
    let count: c_int = if subsamp == TJSAMP_GRAY { 1 } else { 3 };
    (0..count)
        .map(|c: c_int| {
            (
                tj3YUVPlaneWidth(c, width, subsamp),
                tj3YUVPlaneHeight(c, height, subsamp),
            )
        })
        .collect()
}

/// Plane buffers with room for every stride used here, filled with [`FILL`].
fn plane_buffers(planes: &[(c_int, c_int)]) -> Vec<Vec<u8>> {
    planes
        .iter()
        .map(|&(width, height): &(c_int, c_int)| vec![FILL; ((width + 8) * height) as usize])
        .collect()
}

fn pixels(width: c_int, height: c_int) -> Vec<u8> {
    (0..(width * height * 3) as usize)
        .map(|i: usize| (i * 7 + i / 96) as u8)
        .collect()
}

/// `strides` is NULL for `None`.
fn stride_pointer(strides: &Option<Vec<c_int>>) -> *const c_int {
    strides.as_ref().map_or(std::ptr::null(), |s| s.as_ptr())
}

fn encode(
    subsamp: c_int,
    (width, height): (c_int, c_int),
    planes: &mut [Vec<u8>],
    strides: &Option<Vec<c_int>>,
) -> (c_int, String) {
    let handle: Handle = Handle::new(TJINIT_COMPRESS, subsamp);
    let source: Vec<u8> = pixels(width, height);
    let mut pointers: Vec<*mut u8> = planes.iter_mut().map(|p| p.as_mut_ptr()).collect();
    // SAFETY: a live handle, `width * height` RGB pixels, and one plane buffer
    // for each plane of the sampling, with room for the longest stride.
    let rc: c_int = unsafe {
        tj3EncodeYUVPlanes8(
            handle.0,
            source.as_ptr(),
            width,
            0,
            height,
            TJPF_RGB,
            pointers.as_mut_ptr(),
            stride_pointer(strides),
        )
    };
    (rc, handle.error())
}

/// The JPEG of the planes, if it was made.
fn compress(
    subsamp: c_int,
    (width, height): (c_int, c_int),
    planes: &[Vec<u8>],
    strides: &Option<Vec<c_int>>,
) -> (c_int, Vec<u8>, String) {
    let handle: Handle = Handle::new(TJINIT_COMPRESS, subsamp);
    let pointers: Vec<*const u8> = planes.iter().map(|p| p.as_ptr()).collect();
    let (mut jpeg, mut size): (*mut u8, usize) = (std::ptr::null_mut(), 0);
    // SAFETY: as in `encode`; the library allocates the output.
    unsafe {
        let rc: c_int = tj3CompressFromYUVPlanes8(
            handle.0,
            pointers.as_ptr(),
            width,
            stride_pointer(strides),
            height,
            &mut jpeg,
            &mut size,
        );
        let made: Vec<u8> = if jpeg.is_null() {
            Vec::new()
        } else {
            std::slice::from_raw_parts(jpeg, size).to_vec()
        };
        tj3Free(jpeg.cast::<c_void>());
        (rc, made, handle.error())
    }
}

fn decode(
    subsamp: c_int,
    (width, height): (c_int, c_int),
    planes: &[Vec<u8>],
    strides: &Option<Vec<c_int>>,
) -> (c_int, Vec<u8>, String) {
    let handle: Handle = Handle::new(TJINIT_DECOMPRESS, subsamp);
    let pointers: Vec<*const u8> = planes.iter().map(|p| p.as_ptr()).collect();
    let mut out: Vec<u8> = vec![FILL; (width * height * 3) as usize];
    // SAFETY: as in `encode`, with `width * height` RGB pixels to write.
    let rc: c_int = unsafe {
        tj3DecodeYUVPlanes8(
            handle.0,
            pointers.as_ptr(),
            stride_pointer(strides),
            out.as_mut_ptr(),
            width,
            0,
            height,
            TJPF_RGB,
        )
    };
    (rc, out, handle.error())
}

/// One stride at a time is shorter than its plane, whichever plane it is, by
/// one sample or by its sign alone.
#[test]
fn a_stride_shorter_than_its_plane_is_refused_before_anything_is_written() {
    for subsamp in SAMPLINGS {
        for size in SIZES {
            let planes: Vec<(c_int, c_int)> = planes_of(size.0, size.1, subsamp);
            for (which, &(width, _)) in planes.iter().enumerate() {
                for stride in [width - 1, 1, -1, -width, -width - 7] {
                    let mut strides: Vec<c_int> = vec![0; planes.len()];
                    strides[which] = stride;
                    let strides: Option<Vec<c_int>> = Some(strides);
                    let label: String =
                        format!("sampling {subsamp}, {size:?}, plane {which}, stride {stride}");

                    let mut buffers: Vec<Vec<u8>> = plane_buffers(&planes);
                    let (rc, error) = encode(subsamp, size, &mut buffers, &strides);
                    assert_eq!(rc, -1, "encode, {label}");
                    assert!(error.ends_with(REFUSED), "encode, {label}: {error}");
                    assert!(
                        buffers.iter().flatten().all(|&byte: &u8| byte == FILL),
                        "encode, {label}: a plane was written"
                    );

                    let (rc, jpeg, error) = compress(subsamp, size, &buffers, &strides);
                    assert_eq!((rc, jpeg.len()), (-1, 0), "compress, {label}");
                    assert!(error.ends_with(REFUSED), "compress, {label}: {error}");

                    let (rc, out, error) = decode(subsamp, size, &buffers, &strides);
                    assert_eq!(rc, -1, "decode, {label}");
                    assert!(error.ends_with(REFUSED), "decode, {label}: {error}");
                    assert!(
                        out.iter().all(|&byte: &u8| byte == FILL),
                        "decode, {label}: the image was written"
                    );
                }
            }
        }
    }
}

/// No strides, zeros and the planes' own widths are one layout, and a longer
/// stride only moves the rows apart.
#[test]
fn every_other_stride_is_served_as_before() {
    for subsamp in SAMPLINGS {
        for size in SIZES {
            let planes: Vec<(c_int, c_int)> = planes_of(size.0, size.1, subsamp);
            let widths: Vec<c_int> = planes.iter().map(|&(width, _)| width).collect();
            let mut first: Option<(Vec<Vec<u8>>, Vec<u8>, Vec<u8>)> = None;
            for strides in [
                None,
                Some(vec![0; planes.len()]),
                Some(widths.clone()),
                Some(widths.iter().map(|width: &c_int| width + 7).collect()),
            ] {
                let label: String = format!("sampling {subsamp}, {size:?}, {strides:?}");
                let mut buffers: Vec<Vec<u8>> = plane_buffers(&planes);
                let (rc, error) = encode(subsamp, size, &mut buffers, &strides);
                assert_eq!(rc, 0, "encode, {label}: {error}");

                // Every sample of the rows, and that nothing else was touched.
                let mut rows: Vec<Vec<u8>> = Vec::new();
                for (c, (buffer, &(width, height))) in buffers.iter().zip(&planes).enumerate() {
                    let given: c_int = strides.as_ref().map_or(0, |s| s[c]);
                    let stride: usize = if given == 0 { width } else { given } as usize;
                    let mut left: Vec<u8> = buffer.clone();
                    let mut plane: Vec<u8> = Vec::new();
                    for row in 0..height as usize {
                        let samples: std::ops::Range<usize> =
                            row * stride..row * stride + width as usize;
                        plane.extend_from_slice(&buffer[samples.clone()]);
                        left[samples].fill(FILL);
                    }
                    assert!(
                        left.iter().all(|&byte: &u8| byte == FILL),
                        "encode, {label}: plane {c} was written outside its rows"
                    );
                    rows.push(plane);
                }

                let (rc, jpeg, error) = compress(subsamp, size, &buffers, &strides);
                // P4-167: a size that the sampling does not divide is refused.
                let divides: bool = widths[0] == size.0 && planes[0].1 == size.1;
                assert_eq!(
                    rc,
                    if divides { 0 } else { -1 },
                    "compress, {label}: {error}"
                );
                let (rc, out, error) = decode(subsamp, size, &buffers, &strides);
                assert_eq!(rc, 0, "decode, {label}: {error}");

                match &first {
                    None => first = Some((rows, jpeg, out)),
                    Some(first) => assert!(
                        *first == (rows, jpeg, out),
                        "{label}: differs from the call without strides"
                    ),
                }
            }
        }
    }
}

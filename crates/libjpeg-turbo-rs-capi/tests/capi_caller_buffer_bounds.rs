//! TurboJPEG functions that write into a buffer of their caller's, called with
//! buffers of exactly the documented size and guard bytes on both sides.
//!
//! The invariant behind P4-351 to P4-354: such a function writes no byte
//! outside the size that `TJSCALED`, `tj3YUVBufSize`, `tj3YUVPlaneSize`, the
//! `width` and `height` arguments or, under `TJPARAM_NOREALLOC`, `*jpegSize`
//! give the buffer, or it fails before it writes. This file has the functions
//! without such a test of their own: the YUV functions in both directions, the
//! compressors and the lossless transforms. The other decompressors are in
//!
//! - `capi_p4_351_legacy_decompress_size.rs`: `tjDecompress2`;
//! - `capi_p4_352_high_precision_scaling.rs`: `tj3Decompress8/12/16`;
//! - `capi_p4_353_classic_scaled_rows.rs` and
//!   `capi_p4_267_high_precision_row_bounds.rs`: the reads of the classic API.
//!
//! The destinations of the classic compressor are not covered here;
//! `capi_classic_dest_ownership.rs` has `jpeg_mem_dest`.
//!
//! What the functions write is compared with C in the suites of each function.
//! Here only where they write is checked, so each test counts the calls that
//! were served: a change that refuses them all would pass otherwise.

use std::ffi::{c_int, c_void};

use libjpeg_turbo_rs_capi::legacy::{tjCompress2, tjDecodeYUV, tjEncodeYUV3, tjTransform};
use libjpeg_turbo_rs_capi::transform::{TJXOP_HFLIP, TJXOP_NONE, TJXOP_ROT90};
use libjpeg_turbo_rs_capi::{
    tj3Compress12, tj3Compress16, tj3Compress8, tj3CompressFromYUV8, tj3CompressFromYUVPlanes8,
    tj3DecodeYUV8, tj3DecodeYUVPlanes8, tj3DecompressHeader, tj3DecompressToYUV8,
    tj3DecompressToYUVPlanes8, tj3Destroy, tj3EncodeYUV8, tj3EncodeYUVPlanes8, tj3Free,
    tj3GetScalingFactors, tj3Init, tj3JPEGBufSize, tj3Set, tj3SetScalingFactor, tj3Transform,
    tj3YUVBufSize, tj3YUVPlaneSize, tj3YUVPlaneWidth, TjRegion, TjScalingFactor, TjTransform,
};

#[path = "support/unsigned_long.rs"]
mod unsigned_long;
use unsigned_long::ULong;

const TJINIT_COMPRESS: c_int = 0;
const TJINIT_DECOMPRESS: c_int = 1;
const TJINIT_TRANSFORM: c_int = 2;
const TJPARAM_BOTTOMUP: c_int = 1;
const TJPARAM_NOREALLOC: c_int = 2;
const TJPARAM_QUALITY: c_int = 3;
const TJPARAM_SUBSAMP: c_int = 4;
const TJPARAM_PRECISION: c_int = 7;
const TJPARAM_LOSSLESS: c_int = 15;
const TJFLAG_NOREALLOC: c_int = 1024;
const TJSAMP_444: c_int = 0;
const TJSAMP_GRAY: c_int = 3;
/// 4:4:4, 4:2:2, 4:2:0, grayscale, 4:4:0, 4:1:1 and 4:4:1.
const SAMPLINGS: std::ops::RangeInclusive<c_int> = 0..=6;
/// One pixel, less than a block, whole MCUs of every sampling, and two sizes
/// that end inside a chroma sample.
const SIZES: [(c_int, c_int); 5] = [(1, 1), (7, 5), (32, 32), (33, 17), (35, 33)];
const TJPF_GRAY: c_int = 6;
/// (`TJPF_*`, bytes a pixel): RGB, BGRX, grayscale and ARGB.
const FORMATS: [(c_int, c_int); 4] = [(0, 3), (3, 4), (TJPF_GRAY, 1), (10, 4)];

const FILL: u8 = 0xA5;
/// More than any whole image here, so that an overrun stays inside the block
/// and is counted.
const GUARD: usize = 32 * 1024;

/// Buffers of the caller's with guard bytes before, between and behind them.
struct Guarded {
    block: Vec<u8>,
    /// Offset and size of each buffer.
    buffers: Vec<(usize, usize)>,
}

impl Guarded {
    fn new(sizes: &[usize]) -> Self {
        let mut buffers: Vec<(usize, usize)> = Vec::new();
        let mut offset: usize = GUARD;
        for &size in sizes {
            buffers.push((offset, size));
            offset += size + GUARD;
        }
        Self {
            block: vec![FILL; offset],
            buffers,
        }
    }

    fn pointers(&mut self) -> Vec<*mut u8> {
        let block: *mut u8 = self.block.as_mut_ptr();
        self.buffers
            .iter()
            // SAFETY: every offset lies inside the block.
            .map(|&(offset, _)| unsafe { block.add(offset) })
            .collect()
    }

    /// Fails if a guard byte changed.
    fn check(mut self, label: &str) {
        for &(offset, size) in &self.buffers {
            self.block[offset..offset + size].fill(FILL);
        }
        let written: usize = self.block.iter().filter(|&&byte| byte != FILL).count();
        assert_eq!(written, 0, "{label}: bytes written outside the buffers");
    }
}

struct Handle(*mut c_void);

impl Handle {
    fn new(init: c_int, parameters: &[(c_int, c_int)]) -> Self {
        let handle: *mut c_void = tj3Init(init);
        assert!(!handle.is_null());
        for &(parameter, value) in parameters {
            // SAFETY: a live handle.
            assert_eq!(unsafe { tj3Set(handle, parameter, value) }, 0);
        }
        Self(handle)
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: created by `tj3Init` and destroyed once.
        unsafe { tj3Destroy(self.0) };
    }
}

/// Bytes with enough detail that a compressed size depends on them.
fn noise(len: usize) -> Vec<u8> {
    let mut state: u32 = 1;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (state >> 16) as u8
        })
        .collect()
}

fn plane_count(subsamp: c_int) -> c_int {
    if subsamp == TJSAMP_GRAY {
        1
    } else {
        3
    }
}

/// The strides to call a planar function with, `None` for NULL, and the
/// documented size of each plane at them.
fn plane_layouts(
    width: c_int,
    height: c_int,
    subsamp: c_int,
) -> Vec<(Option<Vec<c_int>>, Vec<usize>)> {
    let widths: Vec<c_int> = (0..plane_count(subsamp))
        .map(|c: c_int| tj3YUVPlaneWidth(c, width, subsamp))
        .collect();
    let longer: Vec<c_int> = widths.iter().map(|width: &c_int| width + 7).collect();
    [None, Some(widths), Some(longer)]
        .into_iter()
        .map(|strides: Option<Vec<c_int>>| {
            let sizes: Vec<usize> = (0..plane_count(subsamp))
                .map(|c: c_int| {
                    let stride: c_int = strides.as_ref().map_or(0, |s| s[c as usize]);
                    tj3YUVPlaneSize(c, width, stride, height, subsamp)
                })
                .collect();
            assert!(sizes.iter().all(|&size: &usize| size > 0));
            (strides, sizes)
        })
        .collect()
}

fn stride_pointer(strides: &Option<Vec<c_int>>) -> *const c_int {
    strides.as_ref().map_or(std::ptr::null(), |s| s.as_ptr())
}

#[test]
fn yuv_encoders_write_only_the_planes() {
    let mut served: usize = 0;
    for subsamp in SAMPLINGS {
        let handle: Handle = Handle::new(TJINIT_COMPRESS, &[(TJPARAM_SUBSAMP, subsamp)]);
        for (width, height) in SIZES {
            for (format, bytes) in FORMATS {
                // Upstream refuses to make chroma planes from grayscale
                // pixels, and this library does not yet (P4-166).
                if format == TJPF_GRAY && subsamp != TJSAMP_GRAY {
                    continue;
                }
                let pixels: Vec<u8> = noise((width * height * bytes) as usize);
                let label: String = format!("{width}x{height}, sampling {subsamp}, {format}");
                for align in [1, 2, 32] {
                    let size: usize = tj3YUVBufSize(width, align, height, subsamp);
                    for legacy in [false, true] {
                        let mut yuv: Guarded = Guarded::new(&[size]);
                        // SAFETY: a live handle, `width * height` pixels and
                        // the documented destination.
                        let rc: c_int = unsafe {
                            let (from, to) = (pixels.as_ptr(), yuv.pointers()[0]);
                            if legacy {
                                tjEncodeYUV3(
                                    handle.0, from, width, 0, height, format, to, align, subsamp, 0,
                                )
                            } else {
                                tj3EncodeYUV8(handle.0, from, width, 0, height, format, to, align)
                            }
                        };
                        yuv.check(&format!("{label}, align {align}, legacy {legacy}"));
                        served += usize::from(rc == 0);
                    }
                }
                for (strides, sizes) in plane_layouts(width, height, subsamp) {
                    let mut planes: Guarded = Guarded::new(&sizes);
                    // SAFETY: as above, with one plane of the documented size
                    // and one stride for each component.
                    let rc: c_int = unsafe {
                        tj3EncodeYUVPlanes8(
                            handle.0,
                            pixels.as_ptr(),
                            width,
                            0,
                            height,
                            format,
                            planes.pointers().as_mut_ptr(),
                            stride_pointer(&strides),
                        )
                    };
                    planes.check(&format!("{label}, strides {strides:?}"));
                    served += usize::from(rc == 0);
                }
            }
        }
    }
    assert_eq!(served, (6 * 3 + 4) * 5 * 9, "every call is served");
}

#[test]
fn yuv_decoders_write_only_the_image() {
    let mut served: usize = 0;
    for (subsamp, bottom_up) in SAMPLINGS.flat_map(|s: c_int| [(s, 0), (s, 1)]) {
        let handle: Handle = Handle::new(
            TJINIT_DECOMPRESS,
            &[(TJPARAM_SUBSAMP, subsamp), (TJPARAM_BOTTOMUP, bottom_up)],
        );
        for (width, height) in SIZES {
            let packed: Vec<u8> = noise(tj3YUVBufSize(width, 4, height, subsamp));
            for (format, bytes) in FORMATS {
                let row: c_int = width * bytes;
                for pitch in [0, row, row + 5] {
                    let stride: c_int = if pitch == 0 { row } else { pitch };
                    let size: usize = (stride * (height - 1) + row) as usize;
                    let label: String = format!(
                        "{width}x{height}, sampling {subsamp}, {format}, pitch {pitch}, \
                         bottom-up {bottom_up}"
                    );
                    for legacy in [false, true] {
                        let mut image: Guarded = Guarded::new(&[size]);
                        // SAFETY: a live handle, a packed source of the
                        // documented size, and rows of `stride` bytes.
                        let rc: c_int = unsafe {
                            let (from, to) = (packed.as_ptr(), image.pointers()[0]);
                            if legacy {
                                let flags: c_int = 2 * bottom_up; // TJFLAG_BOTTOMUP
                                tjDecodeYUV(
                                    handle.0, from, 4, subsamp, to, width, pitch, height, format,
                                    flags,
                                )
                            } else {
                                tj3DecodeYUV8(handle.0, from, 4, to, width, pitch, height, format)
                            }
                        };
                        image.check(&format!("{label}, legacy {legacy}"));
                        served += usize::from(rc == 0);
                    }
                    for (strides, sizes) in plane_layouts(width, height, subsamp) {
                        let planes: Vec<Vec<u8>> = sizes.iter().map(|&len| noise(len)).collect();
                        let from: Vec<*const u8> = planes.iter().map(|p| p.as_ptr()).collect();
                        let mut image: Guarded = Guarded::new(&[size]);
                        // SAFETY: as above, with one source plane and one
                        // stride for each component.
                        let rc: c_int = unsafe {
                            tj3DecodeYUVPlanes8(
                                handle.0,
                                from.as_ptr(),
                                stride_pointer(&strides),
                                image.pointers()[0],
                                width,
                                pitch,
                                height,
                                format,
                            )
                        };
                        image.check(&format!("{label}, strides {strides:?}"));
                        served += usize::from(rc == 0);
                    }
                }
            }
        }
    }
    assert_eq!(served, 14 * 5 * 4 * 3 * 5, "every call is served");
}

/// A JPEG of `noise` with the given sampling, from this library.
fn jpeg(width: c_int, height: c_int, subsamp: c_int) -> Vec<u8> {
    let handle: Handle = Handle::new(
        TJINIT_COMPRESS,
        &[(TJPARAM_SUBSAMP, subsamp), (TJPARAM_QUALITY, 90)],
    );
    let pixels: Vec<u8> = noise((width * height * 3) as usize);
    let (mut out, mut size): (*mut u8, usize) = (std::ptr::null_mut(), 0);
    // SAFETY: a live handle, `width * height` RGB pixels, and an output that
    // the library allocates and `tj3Free` returns.
    unsafe {
        let rc: c_int = tj3Compress8(
            handle.0,
            pixels.as_ptr(),
            width,
            0,
            height,
            0,
            &mut out,
            &mut size,
        );
        assert_eq!(rc, 0);
        let bytes: Vec<u8> = std::slice::from_raw_parts(out, size).to_vec();
        tj3Free(out.cast::<c_void>());
        bytes
    }
}

#[test]
fn decompressors_to_yuv_write_only_the_scaled_planes() {
    let mut count: c_int = 0;
    // SAFETY: a live out-parameter, then the library's static table of `count`
    // factors.
    let factors: &[TjScalingFactor] = unsafe {
        let table: *const TjScalingFactor = tj3GetScalingFactors(&mut count);
        assert!(!table.is_null());
        std::slice::from_raw_parts(table, count as usize)
    };
    assert_eq!(factors.len(), 16);
    let mut served: usize = 0;
    for subsamp in SAMPLINGS {
        for (width, height) in SIZES {
            let source: Vec<u8> = jpeg(width, height, subsamp);
            for factor in factors {
                // TJSCALED
                let scaled =
                    |dimension: c_int| (dimension * factor.num + factor.denom - 1) / factor.denom;
                let (w, h): (c_int, c_int) = (scaled(width), scaled(height));
                let handle: Handle = Handle::new(TJINIT_DECOMPRESS, &[]);
                // SAFETY: a live handle and the whole JPEG.
                unsafe {
                    assert_eq!(
                        tj3DecompressHeader(handle.0, source.as_ptr(), source.len()),
                        0
                    );
                    assert_eq!(tj3SetScalingFactor(handle.0, *factor), 0);
                }
                let label: String = format!(
                    "{width}x{height}, sampling {subsamp}, factor {}/{}",
                    factor.num, factor.denom
                );
                for align in [1, 32] {
                    let mut yuv: Guarded = Guarded::new(&[tj3YUVBufSize(w, align, h, subsamp)]);
                    // SAFETY: as above, with the documented destination.
                    let rc: c_int = unsafe {
                        let to: *mut u8 = yuv.pointers()[0];
                        tj3DecompressToYUV8(handle.0, source.as_ptr(), source.len(), to, align)
                    };
                    yuv.check(&format!("{label}, align {align}"));
                    served += usize::from(rc == 0);
                }
                for (strides, sizes) in plane_layouts(w, h, subsamp) {
                    let mut planes: Guarded = Guarded::new(&sizes);
                    // SAFETY: as above, with one plane and one stride for each
                    // component.
                    let rc: c_int = unsafe {
                        tj3DecompressToYUVPlanes8(
                            handle.0,
                            source.as_ptr(),
                            source.len(),
                            planes.pointers().as_mut_ptr(),
                            stride_pointer(&strides),
                        )
                    };
                    planes.check(&format!("{label}, strides {strides:?}"));
                    served += usize::from(rc == 0);
                }
            }
        }
    }
    assert_eq!(served, 7 * 5 * 16 * 5, "every call is served");
}

/// Calls `compress(&mut buffer, &mut size)` with a buffer of each capacity and
/// returns how many calls were served. The size of the JPEG must be served and
/// one byte less must not.
fn check_capacities(
    label: &str,
    capacities: &[usize],
    compress: &dyn Fn(*mut *mut u8, *mut usize) -> c_int,
) -> usize {
    let mut roomy: Guarded = Guarded::new(&[GUARD]);
    let (mut buffer, mut needed): (*mut u8, usize) = (roomy.pointers()[0], GUARD);
    assert_eq!(compress(&mut buffer, &mut needed), 0, "{label}");
    roomy.check(label);
    let mut served: usize = 0;
    for &capacity in capacities
        .iter()
        .chain(&[1, needed / 2, needed - 1, needed + 1])
    {
        let mut jpeg: Guarded = Guarded::new(&[capacity]);
        let given: *mut u8 = jpeg.pointers()[0];
        let (mut buffer, mut size): (*mut u8, usize) = (given, capacity);
        let rc: c_int = compress(&mut buffer, &mut size);
        assert_eq!(buffer, given, "{label}: the buffer was replaced");
        jpeg.check(&format!("{label}, {capacity} of {needed} bytes"));
        assert_eq!(
            rc == 0,
            capacity >= needed,
            "{label}, {capacity} of {needed} bytes"
        );
        served += usize::from(rc == 0);
    }
    served
}

#[test]
fn compressors_and_transforms_write_only_what_the_buffer_holds() {
    let mut served: usize = 0;
    let (width, height): (c_int, c_int) = (32, 32); // whole MCUs of every sampling (P4-167)
    let pixels: Vec<u8> = noise((width * height * 3) as usize);
    let twelve: Vec<i16> = pixels.iter().map(|&p| i16::from(p) * 16).collect();
    let sixteen: Vec<u16> = pixels.iter().map(|&p| u16::from(p) * 257).collect();
    for subsamp in SAMPLINGS {
        let handle: Handle = Handle::new(
            TJINIT_COMPRESS,
            &[
                (TJPARAM_SUBSAMP, subsamp),
                (TJPARAM_QUALITY, 90),
                (TJPARAM_NOREALLOC, 1),
            ],
        );
        let h: *mut c_void = handle.0;
        let bound: usize = tj3JPEGBufSize(width, height, subsamp);
        let packed: Vec<u8> = noise(tj3YUVBufSize(width, 4, height, subsamp));
        let label = |name: &str| format!("{name}, sampling {subsamp}");
        // SAFETY (each closure): a live handle, a source of the documented
        // size, and a buffer of the capacity it is passed with.
        served += check_capacities(&label("tj3Compress8"), &[bound], &|buffer, size| unsafe {
            tj3Compress8(h, pixels.as_ptr(), width, 0, height, 0, buffer, size)
        });
        served += check_capacities(&label("tj3Compress12"), &[], &|buffer, size| unsafe {
            tj3Compress12(h, twelve.as_ptr(), width, 0, height, 0, buffer, size)
        });
        served += check_capacities(&label("FromYUV8"), &[bound], &|buffer, size| unsafe {
            tj3CompressFromYUV8(h, packed.as_ptr(), width, 4, height, buffer, size)
        });
        for (strides, sizes) in plane_layouts(width, height, subsamp) {
            let planes: Vec<Vec<u8>> = sizes.iter().map(|&len| noise(len)).collect();
            let from: Vec<*const u8> = planes.iter().map(|p| p.as_ptr()).collect();
            served +=
                check_capacities(&label("FromYUVPlanes8"), &[bound], &|buffer, size| unsafe {
                    let strides: *const c_int = stride_pointer(&strides);
                    tj3CompressFromYUVPlanes8(
                        h,
                        from.as_ptr(),
                        width,
                        strides,
                        height,
                        buffer,
                        size,
                    )
                });
        }
        let source: Vec<u8> = jpeg(width, height, subsamp);
        let transformer: Handle = Handle::new(TJINIT_TRANSFORM, &[(TJPARAM_NOREALLOC, 1)]);
        for op in [TJXOP_NONE, TJXOP_HFLIP, TJXOP_ROT90] {
            let transform: TjTransform = transform(op);
            served += check_capacities(&label("tj3Transform"), &[bound], &|buffer, size| unsafe {
                let (from, len): (*const u8, usize) = (source.as_ptr(), source.len());
                tj3Transform(transformer.0, from, len, 1, buffer, size, &transform)
            });
        }

        // The legacy functions take the documented bound for the capacity,
        // whatever `*jpegSize` holds.
        let mut out: Guarded = Guarded::new(&[bound]);
        let (mut buffer, mut size): (*mut u8, ULong) = (out.pointers()[0], 1);
        // SAFETY: as above, with a buffer of the documented bound.
        let rc: c_int = unsafe {
            let from: *const u8 = pixels.as_ptr();
            let flags: c_int = TJFLAG_NOREALLOC;
            tjCompress2(
                h,
                from,
                width,
                0,
                height,
                0,
                &mut buffer,
                &mut size,
                subsamp,
                90,
                flags,
            )
        };
        assert_eq!(rc, 0);
        out.check(&label("tjCompress2"));
        for op in [TJXOP_NONE, TJXOP_HFLIP, TJXOP_ROT90] {
            let transform: TjTransform = transform(op);
            let mut out: Guarded = Guarded::new(&[bound]);
            let (mut buffer, mut size): (*mut u8, ULong) = (out.pointers()[0], 0);
            // SAFETY: as above.
            let rc: c_int = unsafe {
                let (from, len): (*const u8, ULong) = (source.as_ptr(), source.len() as ULong);
                let flags: c_int = TJFLAG_NOREALLOC;
                tjTransform(
                    transformer.0,
                    from,
                    len,
                    1,
                    &mut buffer,
                    &mut size,
                    &transform,
                    flags,
                )
            };
            assert_eq!(rc, 0, "tjTransform {op}");
            out.check(&label("tjTransform"));
        }
    }
    // The bound and one byte more than needed, for 1 + 1 + 3 + 3 functions, and
    // the latter alone for `tj3Compress12`.
    assert_eq!(served, 7 * (8 * 2 + 1), "every sufficient buffer is served");

    let lossless: Handle = Handle::new(
        TJINIT_COMPRESS,
        &[
            (TJPARAM_LOSSLESS, 1),
            (TJPARAM_PRECISION, 16),
            (TJPARAM_SUBSAMP, TJSAMP_444),
            (TJPARAM_NOREALLOC, 1),
        ],
    );
    served = check_capacities("tj3Compress16", &[], &|buffer, size| unsafe {
        let from: *const u16 = sixteen.as_ptr();
        tj3Compress16(lossless.0, from, width, 0, height, 0, buffer, size)
    });
    assert_eq!(served, 1);
}

fn transform(op: c_int) -> TjTransform {
    TjTransform {
        r: TjRegion {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
        },
        op,
        options: 0,
        data: std::ptr::null_mut(),
        custom_filter: None,
    }
}

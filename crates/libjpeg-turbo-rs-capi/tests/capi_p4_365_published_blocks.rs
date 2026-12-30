//! P4-365: blocks that the decompressor publishes are not smaller than
//! libjpeg-turbo's.
//!
//! The room behind a published pointer is measured with the allocator of this
//! process before anything beyond the used part is read, so the answer does not
//! depend on the heap (see `support/fenced_alloc.rs`). The compressor's
//! component array is in `capi_p4_364_component_array.rs`, and the closing NULL
//! of the message table in the unit test of `src/message_table.rs`.

use std::ffi::{c_int, c_void};
use std::os::raw::{c_uint, c_ulong};

use libjpeg_turbo_rs::{compress, PixelFormat, Subsampling};
use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg_CreateDecompress, jpeg_destroy_decompress, jpeg_mem_src, jpeg_read_coefficients,
    jpeg_read_header, jpeg_save_markers, jpeg_std_error, JpegDecompressPublic, JpegErrorMgr,
    JpegMarkerStructPublic,
};

#[path = "support/fenced_alloc.rs"]
mod fenced_alloc;

#[global_allocator]
static GLOBAL: fenced_alloc::FencedAllocator = fenced_alloc::FencedAllocator;

/// `jmorecfg.h`.
const MAX_COMPONENTS: usize = 10;
const JPEG_LIB_VERSION: c_int = 80;
const JPEG_HEADER_OK: c_int = 1;
const M_COM: c_int = 0xFE;
/// What `alloc_large` leaves behind a marker's data at most, where `malloc`
/// aligns to 16: 31 bytes from rounding its size up to 32, and of the 31 spare
/// ones for the alignment the 23 that a 24-byte header leaves.
const MARKER_SLACK: usize = 54;

const SIDE: usize = 16;

/// A decompressor that has read the header of `jpeg`.
struct Decompressor {
    cinfo: *mut JpegDecompressPublic,
    err: *mut JpegErrorMgr,
}

impl Decompressor {
    fn new(jpeg: &[u8], saved_comment: Option<c_uint>) -> Self {
        // SAFETY: both structs are plain C data for which zero is valid. They
        // are reached through these pointers only, as a C program's would be,
        // and `jpeg` outlives the object in every test below.
        unsafe {
            let cinfo: *mut JpegDecompressPublic = Box::into_raw(Box::new(std::mem::zeroed()));
            let err: *mut JpegErrorMgr = Box::into_raw(Box::new(std::mem::zeroed()));
            (*cinfo).err = jpeg_std_error(err);
            jpeg_CreateDecompress(
                cinfo.cast(),
                JPEG_LIB_VERSION,
                std::mem::size_of::<JpegDecompressPublic>(),
            );
            if let Some(limit) = saved_comment {
                jpeg_save_markers(cinfo.cast(), M_COM, limit);
            }
            jpeg_mem_src(cinfo.cast(), jpeg.as_ptr(), jpeg.len() as c_ulong);
            assert_eq!(jpeg_read_header(cinfo.cast(), 1), JPEG_HEADER_OK);
            Self { cinfo, err }
        }
    }
}

impl Drop for Decompressor {
    fn drop(&mut self) {
        // SAFETY: allocated by `new`, destroyed and freed once.
        unsafe {
            jpeg_destroy_decompress(self.cinfo.cast::<c_void>());
            drop(Box::from_raw(self.cinfo));
            drop(Box::from_raw(self.err));
        }
    }
}

fn jpeg(format: PixelFormat) -> Vec<u8> {
    let samples: Vec<u8> = (0..SIDE * SIDE * format.bytes_per_pixel())
        .map(|i: usize| (i * 7 + i / SIDE) as u8)
        .collect();
    compress(&samples, SIDE, SIDE, format, 80, Subsampling::S444).expect("encode the fixture")
}

/// `jpeg` with each of `comments` in a COM segment behind the SOI.
fn with_comments(jpeg: &[u8], comments: &[Vec<u8>]) -> Vec<u8> {
    let mut file: Vec<u8> = jpeg[..2].to_vec();
    for comment in comments {
        file.extend_from_slice(&[0xFF, 0xFE]);
        file.extend_from_slice(&(comment.len() as u16 + 2).to_be_bytes());
        file.extend_from_slice(comment);
    }
    file.extend_from_slice(&jpeg[2..]);
    file
}

/// `jpeg_read_coefficients` returns `whole_image[MAX_COMPONENTS]` of a struct
/// that `jinit_d_coef_controller` has zeroed (`jdcoefct.h:52`,
/// `jdcoefct.c:878`, `:913`).
#[test]
fn the_coefficient_arrays_have_a_slot_for_each_of_max_components() {
    for (format, components) in [
        (PixelFormat::Grayscale, 1),
        (PixelFormat::Rgb, 3),
        (PixelFormat::Cmyk, 4),
    ] {
        let file: Vec<u8> = jpeg(format);
        let decompressor: Decompressor = Decompressor::new(&file, None);
        // SAFETY: a live decompressor whose header has been read.
        let slots: *mut *mut c_void =
            unsafe { jpeg_read_coefficients(decompressor.cinfo.cast()) }.cast();
        assert!(!slots.is_null(), "{format:?}");
        let room: usize = fenced_alloc::room_behind(slots) / std::mem::size_of::<*mut c_void>();
        assert!(
            room >= MAX_COMPONENTS,
            "{format:?}: the list has room for {room} arrays, jdcoefct.h has {MAX_COMPONENTS}"
        );
        // SAFETY: there are that many slots, as just measured.
        let slots: &[*mut c_void] = unsafe { std::slice::from_raw_parts(slots, MAX_COMPONENTS) };
        let used: Vec<bool> = slots.iter().map(|slot| !slot.is_null()).collect();
        let expected: Vec<bool> = (0..MAX_COMPONENTS).map(|i| i < components).collect();
        assert_eq!(used, expected, "{format:?}: slots with an array");
    }
}

/// Upstream keeps a marker's data in one `alloc_large` block with its list node
/// (`jdmarker.c:782-790`), so there is always memory behind the data, also when
/// there is no data.
#[test]
fn a_saved_marker_has_the_room_behind_its_data_that_upstream_leaves() {
    let comments: Vec<Vec<u8>> = [0usize, 1, 5, 31, 32, 33, 300]
        .iter()
        .map(|&length: &usize| (0..length).map(|i: usize| i as u8 | 1).collect())
        .collect();
    let file: Vec<u8> = with_comments(&jpeg(PixelFormat::Grayscale), &comments);
    for limit in [0xFFFFu32, 32, 3] {
        let decompressor: Decompressor = Decompressor::new(&file, Some(limit));
        // SAFETY: a live decompressor; the list is its own until it is destroyed.
        let mut marker: *mut JpegMarkerStructPublic = unsafe { (*decompressor.cinfo).marker_list };
        for comment in &comments {
            let kept: usize = comment.len().min(limit as usize);
            assert!(!marker.is_null(), "{} bytes: no list node", comment.len());
            // SAFETY: a node of the list.
            let node: &JpegMarkerStructPublic = unsafe { &*marker };
            assert_eq!(node.original_length as usize, comment.len());
            assert_eq!(node.data_length as usize, kept);
            let room: usize = fenced_alloc::room_behind(node.data);
            assert!(
                room >= kept + MARKER_SLACK,
                "{} bytes, limit {limit}: a block of {room}, upstream's reaches {}",
                comment.len(),
                kept + MARKER_SLACK
            );
            // SAFETY: the block has that many bytes, as just measured.
            let (data, behind): (&[u8], &[u8]) =
                unsafe { std::slice::from_raw_parts(node.data, room) }.split_at(kept);
            assert_eq!(data, &comment[..kept]);
            assert!(
                behind.iter().all(|&byte: &u8| byte == 0),
                "a string ends here"
            );
            marker = node.next;
        }
        assert!(marker.is_null(), "a node too many");
    }
}

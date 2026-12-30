//! A gray picture decodes straight into the caller's buffer: that takes no
//! memory at all, or one strip if the rows have padding. The decoder asks for
//! memory that makes it faster, and when the allocator refuses it has to go on
//! without. An allocation that cannot fail would end the process instead.
//!
//! The tables of the standard Huffman codes are made once in a process. This
//! file holds one test, so that they are not there yet when it begins.

#![cfg(not(target_arch = "wasm32"))]

mod helpers;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use libjpeg_turbo_rs::{read_header, Decoder, Encoder, HeaderResult, PixelFormat};

thread_local! {
    /// The most bytes that this thread gets at once
    static MOST: Cell<usize> = const { Cell::new(usize::MAX) };
    /// How often it asked for more
    static REFUSALS: Cell<usize> = const { Cell::new(0) };
}

struct Refusing;

fn refuse(bytes: usize) -> bool {
    let is_refused: bool = bytes > MOST.with(Cell::get);
    if is_refused {
        REFUSALS.with(|refusals| refusals.set(refusals.get() + 1));
    }
    is_refused
}

// SAFETY: each method forwards to `System` unchanged, or returns null, which
// `GlobalAlloc` defines as a refusal. Nothing is allocated here: a thread-local
// `Cell` with a constant value and no destructor needs no memory on the targets
// of this test.
unsafe impl GlobalAlloc for Refusing {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if refuse(layout.size()) {
            return core::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if refuse(layout.size()) {
            return core::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if refuse(new_size) {
            return core::ptr::null_mut();
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Refusing = Refusing;

/// The samples of a gray picture, decoded with at most `most` bytes at once, and
/// how often the decoder asked for more.
fn decode<'a>(what: &str, most: usize, header: impl Fn() -> Decoder<'a>) -> (Vec<u8>, usize) {
    let decoder: Decoder<'_> = header();
    let mut without: Vec<u8> = vec![1; decoder.output_buffer_size().expect(what)];
    MOST.with(|cell| cell.set(most));
    let result = decoder.decode_image_into(&mut without);
    MOST.with(|cell| cell.set(usize::MAX));
    let refusals: usize = REFUSALS.with(Cell::take);
    assert_eq!(result.expect(what).bytes_written, without.len(), "{what}");

    // Now with everything that the first decode had to do without
    let mut with: Vec<u8> = vec![2; without.len()];
    header().decode_image_into(&mut with).expect(what);
    assert!(without == with, "{what}: other samples");
    (without, refusals)
}

/// The tables of a JPEG as a stream of their own, and the JPEG without them.
fn split(jpeg: &[u8]) -> [Vec<u8>; 2] {
    let [mut tables, mut body] = [vec![0xFF, 0xD8], vec![0xFF, 0xD8]];
    let mut rest: &[u8] = &jpeg[2..];
    while rest[1] != 0xDA {
        let length: usize = 2 + usize::from(u16::from_be_bytes([rest[2], rest[3]]));
        let has_tables: bool = [0xC4, 0xDB].contains(&rest[1]);
        let stream: &mut Vec<u8> = if has_tables { &mut tables } else { &mut body };
        stream.extend_from_slice(&rest[..length]);
        rest = &rest[length..];
    }
    body.extend_from_slice(rest);
    tables.extend_from_slice(&[0xFF, 0xD9]);
    [tables, body]
}

#[test]
fn a_gray_picture_decodes_when_memory_is_refused() {
    let encode = |width: usize, height: usize, has_own_tables: bool| -> Vec<u8> {
        let mut state: u32 = 1;
        let pixels: Vec<u8> = (0..width * height)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (i % width) as u8 / 2 + (state >> 27) as u8
            })
            .collect();
        Encoder::new(&pixels, width, height, PixelFormat::Grayscale)
            .quality(90)
            .optimize_huffman(has_own_tables)
            .encode()
            .expect("encode")
    };
    let (own, standard) = (encode(256, 256, true), encode(256, 256, false));
    let narrow: Vec<u8> = encode(1, 512, false);
    let [tables, body]: [Vec<u8>; 2] = split(&own);
    let Ok(HeaderResult::TablesOnly(tables)) = read_header(&tables) else {
        panic!("not a stream of tables");
    };

    // Nothing has asked for the standard tables before the first decode.
    // `Decoder::new` does it before the second, and the third one uses them.
    let apart = decode("tables of a stream apart", 0, || {
        Decoder::new_with_tables(&body, &tables).expect("header")
    });
    let with_own = decode("own tables", 0, || Decoder::new(&own).expect("header"));
    let with_standard = decode("standard tables", 0, || {
        Decoder::new(&standard).expect("header")
    });
    // A strip has 64 bytes; the decoder would like to have many at a time.
    let in_strips = decode("one strip", 64, || Decoder::new(&narrow).expect("header"));

    // The tables of the runs, which only 64-bit targets use
    if cfg!(target_pointer_width = "64") {
        for refusals in [apart.1, with_own.1, with_standard.1] {
            assert!(refusals > 0, "no memory was asked for");
        }
    }
    assert_eq!(in_strips.1, 1);
    assert!(apart.0 == with_own.0);
    let djpeg = require_c_tool!("djpeg");
    for (what, jpeg, samples) in [
        ("own_tables", &own, with_own.0),
        ("standard_tables", &standard, with_standard.0),
        ("one_strip", &narrow, in_strips.0),
    ] {
        let (_, _, expected) = helpers::decode_gray_with_c_djpeg(&djpeg, jpeg, what);
        assert!(samples == expected, "{what}: not as djpeg decodes it");
    }
}

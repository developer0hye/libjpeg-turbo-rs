//! Peak heap of [`libjpeg_turbo_rs::for_each_rgb_row`].
//!
//! One `#[test]`, because the counting allocator is process-global and
//! parallel tests would add their allocations to each other's peaks.

use core::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::alloc::{GlobalAlloc, Layout, System};

use libjpeg_turbo_rs::{compress, decompress, for_each_rgb_row, PixelFormat, Subsampling};

struct Counter;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: `alloc` and `dealloc` forward unchanged to `System` and only update
// atomic counters; the default `alloc_zeroed` and `realloc` delegate through
// them.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: layout is forwarded unchanged to the system allocator.
        let ptr: *mut u8 = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            let live: usize = LIVE.fetch_add(layout.size(), SeqCst) + layout.size();
            PEAK.fetch_max(live, SeqCst);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), SeqCst);
        // SAFETY: pointer and layout are the allocator's original pair.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: Counter = Counter;

/// Peak live heap above the level at entry, while `work` runs.
fn peak_during(work: impl FnOnce()) -> usize {
    let base: usize = LIVE.load(SeqCst);
    PEAK.store(base, SeqCst);
    work();
    PEAK.load(SeqCst).saturating_sub(base)
}

#[test]
fn peak_decode_heap_does_not_grow_with_image_height() {
    let width: usize = 1025;

    // Warm up any one-time global table initialization so the first measured
    // height does not include lazy static allocations.
    let warmup: Vec<u8> = compress(
        &[128u8; 16 * 16 * 3],
        16,
        16,
        PixelFormat::Rgb,
        85,
        Subsampling::S420,
    )
    .expect("warmup encode");
    for_each_rgb_row(&warmup, |_| Ok(())).expect("warmup decode");

    for sampling in [Subsampling::S420, Subsampling::S444] {
        let mut peaks: [usize; 2] = [0usize; 2];
        for (idx, height) in [65usize, 2049].into_iter().enumerate() {
            let jpeg: Vec<u8> = {
                let source: Vec<u8> = (0..width * height * 3)
                    .map(|i: usize| (i.wrapping_mul(73) >> 3) as u8)
                    .collect();
                compress(&source, width, height, PixelFormat::Rgb, 85, sampling).expect("encode")
            };

            // Sanity check on the tall image: the whole-frame decoder must
            // allocate at least the RGB output buffer, proving the meter works.
            if idx == 1 {
                let full_peak: usize = peak_during(|| {
                    let image = decompress(&jpeg).expect("full decompress");
                    std::hint::black_box(image.as_bytes());
                });
                assert!(
                    full_peak >= width * height * 3,
                    "{sampling:?}: meter broken: decompress peak {full_peak} B < RGB size {}",
                    width * height * 3
                );
            }

            // JPEG input is already resident in both cases.
            let mut rows: usize = 0;
            peaks[idx] = peak_during(|| {
                for_each_rgb_row(&jpeg, |row: &[u8]| {
                    assert_eq!(row.len(), width * 3);
                    std::hint::black_box(row);
                    rows += 1;
                    Ok(())
                })
                .expect("for_each_rgb_row");
            });
            assert_eq!(rows, height);
        }
        eprintln!("{sampling:?} 65/2049 rows: {peaks:?} B");
        // Measured at width 1025 on aarch64-darwin and x86_64-linux:
        // 75,079 B for 4:2:0 (two strips + row scratch) and 46,753 B for 4:4:4
        // (one strip + row scratch), identical at heights 65 and 2049.
        assert!(peaks[1] <= peaks[0] + 8192, "{sampling:?}: {peaks:?}");
        assert!(peaks[1] < 128 * 1024, "{sampling:?}: {peaks:?}");
    }
}

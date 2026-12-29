use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static REQUESTS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        System.realloc(ptr, layout, new_size)
    }
}

fn record(size: usize) {
    COUNTING.with(|c| {
        if c.get() {
            REQUESTS.with(|r| r.set(r.get() + 1));
            ALLOC_BYTES.with(|b| b.set(b.get() + size));
        }
    });
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Total bytes allocated by `f` on a dedicated thread.
pub fn measure_bytes<F: FnOnce() + Send + 'static>(f: F) -> usize {
    measure_totals(f).1
}

/// Allocation/reallocation requests and cumulative bytes on a dedicated thread.
pub fn measure_totals<F: FnOnce() + Send + 'static>(f: F) -> (usize, usize) {
    std::thread::spawn(move || {
        REQUESTS.with(|r| r.set(0));
        ALLOC_BYTES.with(|b| b.set(0));
        COUNTING.with(|c| c.set(true));
        f();
        COUNTING.with(|c| c.set(false));
        (REQUESTS.with(|r| r.get()), ALLOC_BYTES.with(|b| b.get()))
    })
    .join()
    .expect("measurement thread panicked")
}

//! A global allocator that knows where each block of this process ends.
//!
//! A write past the end of a heap block lands in the allocator's padding or in
//! a neighbour, so whether a test notices it depends on the heap of the day.
//! Here every block is followed by a fence, and every live block is on a list.
//! [`room_behind`] answers how many bytes a published pointer really has behind
//! it, before anything is written, and [`broken_fences`] counts the blocks that
//! were written past their end, up to `FENCE` bytes. Neither answer depends on
//! what the system allocator puts where.
//!
//! A block that came without contents is filled, so memory the library did not
//! initialise reads as `FILL` and not as the zeros of a fresh page.
//!
//! The test that uses it declares the allocator itself:
//!
//! ```ignore
//! #[global_allocator]
//! static GLOBAL: fenced_alloc::FencedAllocator = fenced_alloc::FencedAllocator;
//! ```

// Not every test that includes this file asks both questions.
#![allow(dead_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

/// Bytes behind each block that belong to nobody. More than the six
/// `jpeg_component_info` entries of P4-364.
const FENCE: usize = 1024;

/// What fences and uninitialised memory hold.
pub const FILL: u8 = 0xA5;

/// Live blocks the list can hold. A test process has a few thousand.
const MAX_BLOCKS: usize = 1 << 15;

#[derive(Clone, Copy)]
struct Block {
    start: usize,
    size: usize,
}

struct Blocks {
    live: [Block; MAX_BLOCKS],
    count: usize,
    /// Blocks that were freed with a damaged fence.
    broken: usize,
    /// Set once a block did not fit on the list. No answer is right after that.
    full: bool,
}

struct Shared {
    locked: AtomicBool,
    blocks: UnsafeCell<Blocks>,
}

// SAFETY: `blocks` is only reached through `with_blocks`, which holds `locked`.
unsafe impl Sync for Shared {}

static SHARED: Shared = Shared {
    locked: AtomicBool::new(false),
    blocks: UnsafeCell::new(Blocks {
        live: [Block { start: 0, size: 0 }; MAX_BLOCKS],
        count: 0,
        broken: 0,
        full: false,
    }),
};

/// Run `work` with the list to itself. A spin lock, because a `Mutex` may
/// allocate; `work` must not allocate either.
fn with_blocks<R>(work: impl FnOnce(&mut Blocks) -> R) -> R {
    while SHARED
        .locked
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        std::hint::spin_loop();
    }
    // SAFETY: `locked` was false and is ours now, so no other reference exists.
    let result: R = work(unsafe { &mut *SHARED.blocks.get() });
    SHARED.locked.store(false, Ordering::Release);
    result
}

fn fence_is_whole(block: Block) -> bool {
    (0..FENCE).all(|i: usize| {
        // SAFETY: every listed block is `size + FENCE` bytes long and alive.
        unsafe { ((block.start + block.size + i) as *const u8).read_volatile() == FILL }
    })
}

/// The bytes from `pointer` to the end of the live block it points into.
/// Panics when it points into none.
pub fn room_behind<T>(pointer: *const T) -> usize {
    let address: usize = pointer as usize;
    let (room, full): (Option<usize>, bool) = with_blocks(|blocks: &mut Blocks| {
        let room: Option<usize> = blocks.live[..blocks.count]
            .iter()
            .find(|block: &&Block| (block.start..block.start + block.size).contains(&address))
            .map(|block: &Block| block.start + block.size - address);
        (room, blocks.full)
    });
    assert!(!full, "more than {MAX_BLOCKS} live blocks");
    room.unwrap_or_else(|| panic!("{pointer:p} is in no live block"))
}

/// How many blocks, freed or alive, were written past their end.
pub fn broken_fences() -> usize {
    let (broken, full): (usize, bool) = with_blocks(|blocks: &mut Blocks| {
        let alive: usize = blocks.live[..blocks.count]
            .iter()
            .filter(|block: &&Block| !fence_is_whole(**block))
            .count();
        (blocks.broken + alive, blocks.full)
    });
    assert!(!full, "more than {MAX_BLOCKS} live blocks");
    broken
}

pub struct FencedAllocator;

fn with_fence(layout: Layout) -> Option<Layout> {
    let size: usize = layout.size().checked_add(FENCE)?;
    Layout::from_size_align(size, layout.align()).ok()
}

/// Put the fence behind a new block and the block on the list.
///
/// # Safety
/// `start` is NULL or a block of `size + FENCE` bytes.
unsafe fn enter(start: *mut u8, size: usize) -> *mut u8 {
    if !start.is_null() {
        unsafe { start.add(size).write_bytes(FILL, FENCE) };
        with_blocks(|blocks: &mut Blocks| {
            if blocks.count == MAX_BLOCKS {
                blocks.full = true;
                return;
            }
            blocks.live[blocks.count] = Block {
                start: start as usize,
                size,
            };
            blocks.count += 1;
        });
    }
    start
}

// SAFETY: every block is one of `System`'s, `FENCE` bytes longer than asked
// for and with the alignment asked for. `dealloc` passes the same longer layout
// back. `realloc` is the trait's own, which goes through the three below.
unsafe impl GlobalAlloc for FencedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some(fenced) = with_fence(layout) else {
            return std::ptr::null_mut();
        };
        let start: *mut u8 = unsafe { System.alloc(fenced) };
        if !start.is_null() {
            unsafe { start.write_bytes(FILL, layout.size()) };
        }
        unsafe { enter(start, layout.size()) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let Some(fenced) = with_fence(layout) else {
            return std::ptr::null_mut();
        };
        unsafe { enter(System.alloc_zeroed(fenced), layout.size()) }
    }

    unsafe fn dealloc(&self, start: *mut u8, layout: Layout) {
        with_blocks(|blocks: &mut Blocks| {
            // The youngest first: most blocks do not live long.
            let found: Option<usize> = blocks.live[..blocks.count]
                .iter()
                .rposition(|block: &Block| block.start == start as usize);
            if let Some(at) = found {
                if !fence_is_whole(blocks.live[at]) {
                    blocks.broken += 1;
                }
                blocks.count -= 1;
                blocks.live[at] = blocks.live[blocks.count];
            }
        });
        // SAFETY: `alloc` made this block with the same longer layout, which
        // therefore exists.
        unsafe {
            System.dealloc(
                start,
                Layout::from_size_align_unchecked(layout.size() + FENCE, layout.align()),
            )
        }
    }
}

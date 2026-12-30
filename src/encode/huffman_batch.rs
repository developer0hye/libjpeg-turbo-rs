//! Huffman coding of many blocks at once, for the single-pass 8-bit encoder.
//!
//! The coder in [`huffman_encode`](super::huffman_encode) runs one loop over
//! the non-zero coefficients of each block. Their number changes from block to
//! block, so the branch that ends the loop is hard to predict, and the bit
//! accumulator is tested after every code.
//!
//! [`BlockBatch`] codes up to [`BLOCKS`] blocks in two stages:
//!
//! 1. [`BlockBatch::push`] copies a block into a staging area and lists the
//!    *places* there of everything that becomes a code: the DC difference,
//!    every non-zero AC coefficient, and one "end of block" place behind them.
//!    No branch depends on the coefficients.
//! 2. [`BlockBatch::flush`] walks the list of the whole batch in one loop,
//!    four places a round. The distance between two neighbouring places is the
//!    zero run plus one, so one table lookup by distance, size, sign and plane
//!    yields the finished code, to which the value itself is added.
//!
//! The bytes are those of the block coder. Bits not yet written stay in the
//! [`BitWriter`] between batches, so both coders can take turns in one scan.
//!
//! Coefficients must be in the range of 8-bit samples: AC sizes up to 10 and
//! DC differences of size up to 11. The 12-bit and
//! caller-supplied-coefficient paths keep the block coder.

use alloc::{boxed::Box, vec};

use super::huffman_encode::{build_huff_table, BitWriter, HuffTable};
use super::tables;
#[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))]
use crate::simd::aarch64::huffman_batch as neon;

/// Blocks a batch can hold.
const BLOCKS: usize = 32;

/// Places of one block in the staging area: the DC difference (0), the AC
/// coefficients (1..=63), "end of block" (64) and three that write nothing
/// (65..=67). The rest pads a block to a power of two.
pub(crate) const STRIDE: usize = 128;

/// Size of the staging area. A power of two, so a place has twelve bits.
const STAGED: usize = BLOCKS * STRIDE;

/// Places that a staging kernel may write to. A block lists at most 65; with
/// this much room the kernel's offsets, bytes of up to 255, need no check.
pub(crate) const PLACE_ROOM: usize = 136;

/// Places of a full batch, with the room of the last block.
const PLACES: usize = (BLOCKS - 1) * 65 + PLACE_ROOM;

/// Bytes of a full batch before stuffing. A code and its value take at most 31
/// bits and a block at most 64 of them (a run of sixteen zeros costs a code of
/// its own, but stands for sixteen coefficients), so 248 bytes a block, and
/// up to eight bytes that were pending.
const RAW: usize = 8192;
const _: () = assert!(BLOCKS * 248 + 8 <= RAW);

/// Added to every staged chroma value, so that the value alone tells which
/// tables code it. Luma values stay below half of it.
const CHROMA_BIAS: i16 = 8192;

/// Staged in place of a DC difference of zero. "End of block" is staged as a
/// zero too, and behind a block without AC coefficients both have the same
/// distance; no real difference is this large.
const NO_DIFFERENCE: i16 = 4095;

/// Set in the length of an entry that needs more than one code: a run of 32
/// zeros or more, or one of 16 or more whose codes do not fit into 32 bits.
const SPLIT: u64 = 64 << 32;

/// Longest four codes that fit into the accumulator beside seven pending bits.
/// Below [`SPLIT`]'s length, so one comparison finds both cases.
const LONGEST_ROUND: u64 = 57;

/// What selects a code besides the distance: the size (bits 0..=3), the sign
/// (bit 4) and the plane (bit 5) of a staged value.
///
/// An enum and not a `u8`: the compiler then knows that a class is below 64,
/// and the inner loop needs neither a mask nor a bounds check.
#[rustfmt::skip]
#[derive(Clone, Copy)]
#[repr(u8)]
enum Class {
    C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, C10, C11, C12, C13, C14, C15,
    C16, C17, C18, C19, C20, C21, C22, C23, C24, C25, C26, C27, C28, C29, C30, C31,
    C32, C33, C34, C35, C36, C37, C38, C39, C40, C41, C42, C43, C44, C45, C46, C47,
    C48, C49, C50, C51, C52, C53, C54, C55, C56, C57, C58, C59, C60, C61, C62, C63,
}

#[rustfmt::skip]
const CLASSES: [Class; 64] = {
    use Class::*;
    [
        C0, C1, C2, C3, C4, C5, C6, C7, C8, C9, C10, C11, C12, C13, C14, C15,
        C16, C17, C18, C19, C20, C21, C22, C23, C24, C25, C26, C27, C28, C29, C30, C31,
        C32, C33, C34, C35, C36, C37, C38, C39, C40, C41, C42, C43, C44, C45, C46, C47,
        C48, C49, C50, C51, C52, C53, C54, C55, C56, C57, C58, C59, C60, C61, C62, C63,
    ]
};

const NEGATIVE: usize = 16;
const CHROMA: usize = 32;

/// The class of every staged value, indexed by the value as `u16`.
///
/// [`NO_DIFFERENCE`] gets size 0 with the sign set, which no value has.
static CLASS: [Class; 65536] = {
    let mut table: [Class; 65536] = [Class::C0; 65536];
    let mut i: usize = 0;
    while i < 65536 {
        let staged: i32 = i as u16 as i16 as i32;
        let (value, plane): (i32, usize) = if staged >= CHROMA_BIAS as i32 / 2 {
            (staged - CHROMA_BIAS as i32, CHROMA)
        } else {
            (staged, 0)
        };
        let class: usize = if value == NO_DIFFERENCE as i32 {
            NEGATIVE
        } else {
            let size: usize = (32 - value.unsigned_abs().leading_zeros()) as usize & 15;
            size | if value < 0 { NEGATIVE } else { 0 }
        };
        table[i] = CLASSES[plane | class];
        i += 1;
    }
    table
};

const ENTRIES: usize = 64 * 64;

/// The codes for every distance (its low six bits) and class, as
/// `length << 32 | bits`, and behind them each plane's code for sixteen zeros.
///
/// `bits + staged value`, in 32-bit wrapping arithmetic, is the code followed
/// by the value's magnitude bits. For a positive value those bits are the
/// value; for a negative one they are the value minus one, modulo two to the
/// size (T.81 F.1.2.1). The entry makes up for that, for the bias, and for
/// the 65536 that a negative value has too much as a `u16`.
///
/// The distance to a DC difference is always 64, which is row 0. Row 0 also
/// holds "end of block" behind a DC difference alone.
type Entries = [u64; ENTRIES + 2];

const fn entry(code: u64, length: u32, less: i32) -> u64 {
    (length as u64) << 32 | (code as u32).wrapping_sub(less as u32) as u64
}

const fn fill_entries(entries: &mut Entries, dc: [&HuffTable; 2], ac: [&HuffTable; 2]) {
    let mut plane: usize = 0;
    while plane < 2 {
        let (dc, ac): (&HuffTable, &HuffTable) = (dc[plane], ac[plane]);
        let bias: i32 = plane as i32 * CHROMA_BIAS as i32;
        let zeros: (u64, u32) = (ac.ehufco[0xF0] as u64, ac.ehufsi[0xF0] as u32);
        entries[ENTRIES + plane] = entry(zeros.0, zeros.1, 0);

        // "End of block": nothing where the last coefficient is not zero.
        let end: usize = plane * CHROMA;
        let mut row: usize = 0;
        while row < 64 {
            entries[row << 6 | end] = if row == 1 {
                entry(0, 0, bias)
            } else {
                entry(ac.ehufco[0] as u64, ac.ehufsi[0] as u32, bias)
            };
            row += 1;
        }

        entries[end | NEGATIVE] = entry(
            dc.ehufco[0] as u64,
            dc.ehufsi[0] as u32,
            bias + NO_DIFFERENCE as i32,
        );

        let mut size: usize = 1;
        while size < 16 {
            let mut negative: usize = 0;
            while negative < 2 {
                let class: usize = end | (negative * NEGATIVE) | size;
                let less: i32 = if negative == 0 {
                    bias
                } else {
                    // A biased chroma value is positive as a `u16`.
                    bias + 1 - (1 << size) + if plane == 0 { 65536 } else { 0 }
                };
                entries[class] = entry(
                    (dc.ehufco[size] as u64) << size,
                    dc.ehufsi[size] as u32 + size as u32,
                    less,
                );
                let mut row: usize = 1;
                while row < 64 {
                    let mut value: u64 = SPLIT;
                    if row <= 32 {
                        let symbol: usize = ((row - 1) & 15) << 4 | size;
                        let mut code: u64 = ac.ehufco[symbol] as u64;
                        let mut length: u32 = ac.ehufsi[symbol] as u32;
                        if row > 16 {
                            code |= zeros.0 << length;
                            length += zeros.1;
                        }
                        length += size as u32;
                        if length <= 32 {
                            value = entry(code << size, length, less);
                        }
                    }
                    entries[row << 6 | class] = value;
                    row += 1;
                }
                negative += 1;
            }
            size += 1;
        }
        plane += 1;
    }
}

/// The entries of the Annex K tables.
static STANDARD_ENTRIES: Entries = {
    let mut entries: Entries = [0; ENTRIES + 2];
    let dc_luma: HuffTable =
        build_huff_table(&tables::DC_LUMINANCE_BITS, &tables::DC_LUMINANCE_VALUES);
    let ac_luma: HuffTable =
        build_huff_table(&tables::AC_LUMINANCE_BITS, &tables::AC_LUMINANCE_VALUES);
    let dc_chroma: HuffTable =
        build_huff_table(&tables::DC_CHROMINANCE_BITS, &tables::DC_CHROMINANCE_VALUES);
    let ac_chroma: HuffTable =
        build_huff_table(&tables::AC_CHROMINANCE_BITS, &tables::AC_CHROMINANCE_VALUES);
    fill_entries(&mut entries, [&dc_luma, &dc_chroma], [&ac_luma, &ac_chroma]);
    entries
};

/// The tables of a scan, in the form that [`BlockBatch`] uses.
pub(crate) enum BatchTables {
    /// Annex K, computed at compile time.
    Standard,
    /// Tables of the caller.
    Custom(Box<Entries>),
}

impl BatchTables {
    /// `dc` and `ac` hold the luma table and the chroma table.
    pub(crate) fn custom(dc: [&HuffTable; 2], ac: [&HuffTable; 2]) -> Self {
        // On the heap from the start: 32 KiB is much for a caller's stack.
        let mut entries: Box<Entries> = vec![0u64; ENTRIES + 2]
            .into_boxed_slice()
            .try_into()
            .expect("the length is the array's");
        fill_entries(&mut entries, dc, ac);
        Self::Custom(entries)
    }

    fn entries(&self) -> &Entries {
        match self {
            Self::Standard => &STANDARD_ENTRIES,
            Self::Custom(entries) => entries,
        }
    }
}

/// Which of the scan's two pairs of tables codes a block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Plane {
    Luma,
    Chroma,
}

impl Plane {
    const fn bias(self) -> i16 {
        match self {
            Self::Luma => 0,
            Self::Chroma => CHROMA_BIAS,
        }
    }
}

/// Up to [`BLOCKS`] quantized blocks on their way to a [`BitWriter`].
pub(crate) struct BlockBatch {
    tables: BatchTables,
    /// The blocks' values with their plane's bias, [`STRIDE`] places each.
    staged: Box<[i16; STAGED]>,
    /// The places that produce codes, in the scan's order, two bytes each,
    /// little-endian. Bytes and not `u16`, so that a round reads four at once.
    places: Box<[u8; 2 * PLACES]>,
    raw: Box<[u8; RAW + 8]>,
    /// Places listed so far.
    listed: usize,
    blocks: usize,
    #[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))]
    constants: neon::Constants,
}

impl BlockBatch {
    pub(crate) fn new(tables: BatchTables) -> Self {
        const LENGTH: &str = "the length is the array's";
        Self {
            tables,
            staged: vec![0i16; STAGED]
                .into_boxed_slice()
                .try_into()
                .expect(LENGTH),
            places: vec![0u8; 2 * PLACES]
                .into_boxed_slice()
                .try_into()
                .expect(LENGTH),
            raw: vec![0u8; RAW + 8]
                .into_boxed_slice()
                .try_into()
                .expect(LENGTH),
            listed: 0,
            blocks: 0,
            #[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))]
            constants: neon::Constants::new(),
        }
    }

    /// Whether `blocks` more blocks fit before the next [`Self::flush`].
    #[inline(always)]
    pub(crate) fn has_room(&self, blocks: usize) -> bool {
        self.blocks + blocks <= BLOCKS
    }

    /// Add a block of quantized coefficients in zigzag order.
    ///
    /// `prev_dc` is the DC value of the previous block of the component; the
    /// block's own takes its place.
    ///
    /// # Panics
    ///
    /// When the batch is full.
    #[inline]
    pub(crate) fn push(&mut self, coeffs: &[i16; 64], plane: Plane, prev_dc: &mut i16) {
        debug_assert!(
            coeffs[1..].iter().all(|value| value.unsigned_abs() < 1024),
            "AC coefficient outside the range of 8-bit samples"
        );
        let bias: i16 = plane.bias();
        let first: usize = self.blocks * STRIDE;
        let staged: &mut [i16; STRIDE] = block_of(&mut self.staged[..], first);
        let places: &mut [u8; 2 * PLACE_ROOM] = block_of(&mut self.places[..], 2 * self.listed);
        #[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))]
        // SAFETY: NEON is mandatory on AArch64; the kernel has no other
        // requirement.
        let listed: usize = unsafe {
            neon::neon_stage_block(coeffs, &self.constants, bias, first as u16, staged, places)
        };
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little", feature = "simd")))]
        let listed: usize = scalar_stage_block(coeffs, bias, first as u16, staged, places);
        difference(&mut staged[0], bias, prev_dc);
        self.listed += listed;
        self.blocks += 1;
    }

    /// Transform and quantize the block that begins with the first of
    /// `samples`, whose lines are `stride` apart, and add it like
    /// [`Self::push`]. Each sample of the block is the average of `H` by `V`.
    ///
    /// # Panics
    ///
    /// When the batch is full, or when `samples` ends inside the block.
    #[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))]
    #[inline]
    pub(crate) fn push_samples<const H: usize, const V: usize>(
        &mut self,
        samples: &[u8],
        stride: usize,
        quant: &neon::StagingQuant,
        plane: Plane,
        prev_dc: &mut i16,
    ) {
        let bias: i16 = plane.bias();
        let first: usize = self.blocks * STRIDE;
        let staged: &mut [i16; STRIDE] = block_of(&mut self.staged[..], first);
        let places: &mut [u8; 2 * PLACE_ROOM] = block_of(&mut self.places[..], 2 * self.listed);
        // SAFETY: NEON is mandatory on AArch64; the kernel has no other
        // requirement.
        let listed: usize = unsafe {
            neon::neon_stage_samples::<H, V>(
                samples,
                stride,
                quant,
                &self.constants,
                bias,
                first as u16,
                staged,
                places,
            )
        };
        difference(&mut staged[0], bias, prev_dc);
        self.listed += listed;
        self.blocks += 1;
    }

    /// Add a block without AC coefficients whose DC is the previous block's:
    /// what stands for a block outside the image (`jccoefct.c`).
    pub(crate) fn push_dummy(&mut self, plane: Plane) {
        let first: usize = self.blocks * STRIDE;
        self.staged[first] = plane.bias() + NO_DIFFERENCE;
        self.staged[first + 64..first + 68].fill(plane.bias());
        for place in [first, first + 64] {
            self.places[2 * self.listed..2 * self.listed + 2]
                .copy_from_slice(&(place as u16).to_le_bytes());
            self.listed += 1;
        }
        self.blocks += 1;
    }

    /// Write the codes of all blocks to `writer` and empty the batch.
    pub(crate) fn flush(&mut self, writer: &mut BitWriter) {
        if self.blocks == 0 {
            return;
        }
        // Rounds take four places. The last block's silent ones fill up.
        let silent: usize = (self.blocks - 1) * STRIDE + 65;
        for k in 0..3 {
            self.places[2 * (self.listed + k)..2 * (self.listed + k) + 2]
                .copy_from_slice(&((silent + k) as u16).to_le_bytes());
        }
        let rounds: usize = self.listed.div_ceil(4);

        let (acc, bits): (u64, u32) = writer.pending_bits();
        let cursor: Cursor = write_codes(
            &self.staged,
            &self.places[..8 * rounds],
            self.tables.entries(),
            Cursor::resume(&mut self.raw, acc, bits),
            &mut self.raw,
        );
        writer.append_coded(&self.raw[..cursor.len], cursor.acc, cursor.bits as u32);
        self.listed = 0;
        self.blocks = 0;
    }
}

/// The `N` elements of `all` that begin at `at`.
#[inline(always)]
fn block_of<T, const N: usize>(all: &mut [T], at: usize) -> &mut [T; N] {
    (&mut all[at..at + N]).try_into().expect("N elements")
}

/// Turn a staged DC coefficient into its difference to the block before.
#[inline(always)]
fn difference(staged: &mut i16, bias: i16, prev_dc: &mut i16) {
    let value: i16 = staged.wrapping_sub(bias);
    let difference: i16 = value.wrapping_sub(*prev_dc);
    debug_assert!(difference.unsigned_abs() < 2048);
    *prev_dc = value;
    *staged = bias
        + if difference == 0 {
            NO_DIFFERENCE
        } else {
            difference
        };
}

/// Copy `coeffs` with `bias` added to the front of `staged`, stage "end of
/// block" and the silent places behind them, and list the places of the DC
/// coefficient, of every non-zero AC coefficient and of "end of block".
/// `first` is the place of the DC coefficient. Returns the number of places.
///
/// The reference for the staging kernels.
#[cfg(any(
    test,
    not(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))
))]
pub(crate) fn scalar_stage_block(
    coeffs: &[i16; 64],
    bias: i16,
    first: u16,
    staged: &mut [i16; STRIDE],
    places: &mut [u8; 2 * PLACE_ROOM],
) -> usize {
    let mut listed: usize = 0;
    let mut list = |place: u16| {
        places[2 * listed..2 * listed + 2].copy_from_slice(&(first + place).to_le_bytes());
        listed += 1;
    };
    for (place, &value) in coeffs.iter().enumerate() {
        staged[place] = value.wrapping_add(bias);
        if place == 0 || value != 0 {
            list(place as u16);
        }
    }
    staged[64..68].fill(bias);
    list(64);
    listed
}

/// Where the next code goes: `len` bytes stand in the raw buffer, and the low
/// `bits` bits of `acc` (at most seven between rounds) are still to be
/// written. Higher bits of `acc` are left over from earlier codes.
#[derive(Clone, Copy)]
struct Cursor {
    acc: u64,
    bits: u64,
    len: usize,
}

impl Cursor {
    /// Start a batch with the low `bits` bits of `acc` (up to 64) pending.
    fn resume(raw: &mut [u8; RAW + 8], acc: u64, bits: u32) -> Self {
        Cursor {
            acc,
            bits: 0,
            len: 0,
        }
        .put(raw, acc, bits as u64)
    }

    /// Add a code of `length` bits and store all whole bytes.
    ///
    /// By value, because the state must stay in registers over the call to
    /// [`write_singly`].
    #[inline(always)]
    fn put(self, raw: &mut [u8; RAW + 8], code: u64, length: u64) -> Self {
        let acc: u64 = self.acc.wrapping_shl(length as u32) | code;
        let bits: u64 = self.bits + length;
        // The remainder never changes anything (see `RAW`); it lets the
        // compiler drop the bounds check.
        debug_assert!(self.len < RAW, "a batch longer than its buffer");
        let at: usize = self.len % RAW;
        let word: u64 = acc.wrapping_shl(64u32.wrapping_sub(bits as u32));
        raw[at..at + 8].copy_from_slice(&word.to_be_bytes());
        Cursor {
            acc,
            bits: bits & 7,
            len: at + (bits >> 3) as usize,
        }
    }
}

/// The `k`-th of four places that were read as one little-endian word.
#[inline(always)]
fn place(four: u64, k: u32) -> u32 {
    let place: u32 = u32::from((four >> (16 * k)) as u16);
    debug_assert!((place as usize) < STAGED, "a place outside the batch");
    place & (STAGED as u32 - 1)
}

/// The value staged at `place` and the entry for it, `last` being the place
/// before it in the list.
#[inline(always)]
fn look_up(staged: &[i16; STAGED], entries: &Entries, place: u32, last: u32) -> (u16, u64) {
    let value: u16 = staged[place as usize] as u16;
    let row: u32 = place.wrapping_sub(last) & 63;
    (
        value,
        entries[(row << 6 | CLASS[value as usize] as u32) as usize],
    )
}

/// The code of an entry with the magnitude bits of `value`.
#[inline(always)]
fn code(entry: u64, value: u16) -> u64 {
    (entry as u32).wrapping_add(value as u32) as u64
}

/// Write the codes of `places` (whole rounds of four) into `raw`.
fn write_codes(
    staged: &[i16; STAGED],
    places: &[u8],
    entries: &Entries,
    mut cursor: Cursor,
    raw: &mut [u8; RAW + 8],
) -> Cursor {
    // The distance to the first DC difference, as to every other one, is 64.
    let mut last: u32 = 0u32.wrapping_sub(64);
    for round in places.chunks_exact(8) {
        let four: u64 = u64::from_le_bytes(round.try_into().expect("eight bytes"));
        let (p1, p2, p3, p4): (u32, u32, u32, u32) = (
            place(four, 0),
            place(four, 1),
            place(four, 2),
            place(four, 3),
        );
        let (v1, e1): (u16, u64) = look_up(staged, entries, p1, last);
        let (v2, e2): (u16, u64) = look_up(staged, entries, p2, p1);
        let (v3, e3): (u16, u64) = look_up(staged, entries, p3, p2);
        let (v4, e4): (u16, u64) = look_up(staged, entries, p4, p3);

        let (l2, l4): (u64, u64) = (e2 >> 32, e4 >> 32);
        let l34: u64 = (e3 >> 32) + l4;
        let length: u64 = (e1 >> 32) + l2 + l34;
        cursor = if length > LONGEST_ROUND {
            write_singly(staged, four, last, entries, cursor, raw)
        } else {
            let c12: u64 = code(e1, v1).wrapping_shl(l2 as u32) | code(e2, v2);
            let c34: u64 = code(e3, v3).wrapping_shl(l4 as u32) | code(e4, v4);
            cursor.put(raw, c12.wrapping_shl(l34 as u32) | c34, length)
        };
        last = p4;
    }
    cursor
}

/// Write the codes of one round one by one, and codes for sixteen zeros where
/// a run needs them.
#[cold]
#[inline(never)]
fn write_singly(
    staged: &[i16; STAGED],
    four: u64,
    mut last: u32,
    entries: &Entries,
    mut cursor: Cursor,
    raw: &mut [u8; RAW + 8],
) -> Cursor {
    for k in 0..4 {
        let place: u32 = place(four, k);
        let (value, mut entry): (u16, u64) = look_up(staged, entries, place, last);
        let class: usize = CLASS[value as usize] as usize;
        let mut row: usize = place.wrapping_sub(last) as usize & 63;
        while entry & SPLIT != 0 {
            let zeros: u64 = entries[ENTRIES + class / CHROMA];
            cursor = cursor.put(raw, code(zeros, 0), zeros >> 32);
            row -= 16;
            entry = entries[row << 6 | class];
        }
        cursor = cursor.put(raw, code(entry, value), entry >> 32);
        last = place;
    }
    cursor
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::huffman_encode::HuffmanEncoder;

    /// SplitMix64: small, and the same everywhere.
    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z: u64 = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let z: u64 = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, end: usize) -> usize {
            (((self.next() >> 32) * end as u64) >> 32) as usize
        }

        fn one_of<T: Copy>(&mut self, choices: &[T]) -> T {
            choices[self.below(choices.len())]
        }
    }

    /// The tables of a scan in both forms: DC and AC, luma and chroma each.
    struct Tables {
        name: &'static str,
        dc: [HuffTable; 2],
        ac: [HuffTable; 2],
        standard: bool,
    }

    impl Tables {
        fn batch(&self) -> BatchTables {
            if self.standard {
                BatchTables::Standard
            } else {
                BatchTables::custom([&self.dc[0], &self.dc[1]], [&self.ac[0], &self.ac[1]])
            }
        }
    }

    fn all_tables() -> [Tables; 4] {
        let dc = || {
            [
                build_huff_table(&tables::DC_LUMINANCE_BITS, &tables::DC_LUMINANCE_VALUES),
                build_huff_table(&tables::DC_CHROMINANCE_BITS, &tables::DC_CHROMINANCE_VALUES),
            ]
        };
        let ac = || {
            [
                build_huff_table(&tables::AC_LUMINANCE_BITS, &tables::AC_LUMINANCE_VALUES),
                build_huff_table(&tables::AC_CHROMINANCE_BITS, &tables::AC_CHROMINANCE_VALUES),
            ]
        };
        // Every code has 16 bits: the longest rounds, and sixteen zeros never
        // share an entry with the code behind them.
        let long = |values: &[u8]| {
            let mut bits: [u8; 17] = [0; 17];
            bits[16] = values.len() as u8;
            build_huff_table(&bits, values)
        };
        // Symbols without a code, which the block coder writes as nothing but
        // the magnitude bits.
        let partial = |values: &[u8]| {
            let mut bits: [u8; 17] = [0; 17];
            bits[3] = 5;
            build_huff_table(&bits, &values[..5])
        };
        [
            Tables {
                name: "standard",
                dc: dc(),
                ac: ac(),
                standard: true,
            },
            Tables {
                name: "standard as custom",
                dc: dc(),
                ac: ac(),
                standard: false,
            },
            Tables {
                name: "long",
                dc: [
                    long(&tables::DC_LUMINANCE_VALUES),
                    // Another order, so that no symbol has the same code in both.
                    long(&[11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0]),
                ],
                ac: [
                    long(&tables::AC_LUMINANCE_VALUES),
                    long(&tables::AC_CHROMINANCE_VALUES),
                ],
                standard: false,
            },
            Tables {
                name: "partial",
                dc: [
                    partial(&tables::DC_LUMINANCE_VALUES),
                    partial(&tables::DC_CHROMINANCE_VALUES),
                ],
                ac: [
                    partial(&tables::AC_LUMINANCE_VALUES),
                    partial(&tables::AC_CHROMINANCE_VALUES),
                ],
                standard: false,
            },
        ]
    }

    type Block = (Plane, [i16; 64]);

    /// What the coder for single blocks makes of `blocks`.
    fn one_by_one(blocks: &[Block], tables: &Tables) -> Vec<u8> {
        let mut writer: BitWriter = BitWriter::new(64);
        let mut prev_dc: [i16; 2] = [0; 2];
        for (plane, block) in blocks {
            let k: usize = *plane as usize;
            HuffmanEncoder::encode_block(
                &mut writer,
                block,
                &mut prev_dc[k],
                &tables.dc[k],
                &tables.ac[k],
            );
        }
        writer.flush();
        writer.into_vec()
    }

    /// The same in batches. `cut` says before which blocks the batch is
    /// written out although it is not full.
    fn in_batches(blocks: &[Block], tables: &Tables, mut cut: impl FnMut() -> bool) -> Vec<u8> {
        let mut writer: BitWriter = BitWriter::new(64);
        let mut batch: BlockBatch = BlockBatch::new(tables.batch());
        let mut prev_dc: [i16; 2] = [0; 2];
        for (plane, block) in blocks {
            if !batch.has_room(1) || cut() {
                batch.flush(&mut writer);
            }
            batch.push(block, *plane, &mut prev_dc[*plane as usize]);
        }
        batch.flush(&mut writer);
        writer.flush();
        writer.into_vec()
    }

    #[track_caller]
    fn assert_same(got: &[u8], want: &[u8], case: &str) {
        let at: Option<usize> = got.iter().zip(want).position(|(a, b)| a != b);
        assert_eq!(at, None, "{case}: first different byte");
        assert_eq!(got.len(), want.len(), "{case}: length");
    }

    /// A block with coefficients in the range of 8-bit samples, of a random
    /// kind: empty, a few values far apart, or any density.
    fn random_block(random: &mut Random) -> [i16; 64] {
        let mut block: [i16; 64] = [0; 64];
        block[0] = match random.below(4) {
            0 => 0,
            1 => random.one_of(&[-1024, 1023]),
            _ => random.below(2048) as i16 - 1024,
        };
        let largest: usize = random.one_of(&[1, 3, 15, 255, 1023]);
        let value = |random: &mut Random| -> i16 {
            let smaller: usize = 1 + random.below(largest);
            let magnitude: i16 = random.one_of(&[largest, smaller]) as i16;
            random.one_of(&[-magnitude, magnitude])
        };
        match random.below(4) {
            0 => {}
            1 => {
                let mut place: usize = 0;
                loop {
                    place += random.one_of(&[1, 2, 15, 16, 17, 18, 31, 32, 33, 47, 48, 49, 62, 63]);
                    if place > 63 {
                        break;
                    }
                    block[place] = value(random);
                }
            }
            _ => {
                let density: usize = random.below(65);
                for place in 1..64 {
                    if random.below(64) < density {
                        block[place] = value(random);
                    }
                }
            }
        }
        block
    }

    #[test]
    fn random_batches_equal_the_block_coder() {
        let count: usize = if cfg!(miri) { 40 } else { 40_000 };
        for (seed, tables) in all_tables().iter().enumerate() {
            let mut random: Random = Random(seed as u64);
            let blocks: Vec<Block> = (0..count)
                .map(|_| {
                    (
                        random.one_of(&[Plane::Luma, Plane::Chroma]),
                        random_block(&mut random),
                    )
                })
                .collect();
            let want: Vec<u8> = one_by_one(&blocks, tables);
            for cuts in [0, 3, 20] {
                let got: Vec<u8> = in_batches(&blocks, tables, || random.below(64) < cuts);
                assert_same(&got, &want, &format!("{}, {cuts} cuts", tables.name));
            }
        }
    }

    /// Every run with every size and sign, and every DC difference.
    #[test]
    fn every_symbol_equals_the_block_coder() {
        let mut blocks: Vec<Block> = Vec::new();
        for plane in [Plane::Luma, Plane::Chroma] {
            for place in (1..64).step_by(if cfg!(miri) { 21 } else { 1 }) {
                for size in (1..=10).step_by(if cfg!(miri) { 3 } else { 1 }) {
                    for magnitude in [1i16 << (size - 1), (1 << size) - 1] {
                        for value in [magnitude, -magnitude] {
                            let mut block: [i16; 64] = [0; 64];
                            block[place] = value;
                            // One more, so that the run is not always the last.
                            if place + 7 < 64 {
                                block[place + 7] = 1;
                            }
                            blocks.push((plane, block));
                        }
                    }
                }
            }
            for difference in (-2047..=2047i16).step_by(if cfg!(miri) { 311 } else { 1 }) {
                for dc in [-difference / 2, difference - difference / 2] {
                    let mut block: [i16; 64] = [0; 64];
                    block[0] = dc;
                    blocks.push((plane, block));
                }
            }
        }
        for tables in &all_tables() {
            let want: Vec<u8> = one_by_one(&blocks, tables);
            let got: Vec<u8> = in_batches(&blocks, tables, || false);
            assert_same(&got, &want, tables.name);
        }
    }

    /// The most bits that a full batch can hold still fit into its buffer.
    #[test]
    fn a_full_batch_of_the_longest_codes_fits() {
        let mut blocks: Vec<Block> = Vec::new();
        for k in 0..BLOCKS * if cfg!(miri) { 1 } else { 3 } {
            let mut block: [i16; 64] = [1023; 64];
            block[0] = if k % 2 == 0 { -1024 } else { 1023 };
            blocks.push((Plane::Luma, block));
        }
        for tables in &all_tables() {
            let want: Vec<u8> = one_by_one(&blocks, tables);
            let got: Vec<u8> = in_batches(&blocks, tables, || false);
            assert_same(&got, &want, tables.name);
        }
    }

    /// Blocks outside the image: no AC coefficient, the DC of the block before.
    #[test]
    fn dummies_equal_blocks_that_repeat_the_dc() {
        for tables in &all_tables() {
            let mut random: Random = Random(7);
            let mut expected: BitWriter = BitWriter::new(64);
            let mut writer: BitWriter = BitWriter::new(64);
            let mut batch: BlockBatch = BlockBatch::new(tables.batch());
            let (mut prev_dc, mut prev_dc_2): ([i16; 2], [i16; 2]) = ([0; 2], [0; 2]);
            for _ in 0..if cfg!(miri) { 40 } else { 4000 } {
                let plane: Plane = random.one_of(&[Plane::Luma, Plane::Chroma]);
                let k: usize = plane as usize;
                if !batch.has_room(1) {
                    batch.flush(&mut writer);
                }
                let mut block: [i16; 64] = random_block(&mut random);
                if random.below(2) == 0 {
                    batch.push_dummy(plane);
                    block = [0; 64];
                    block[0] = prev_dc[k];
                } else {
                    batch.push(&block, plane, &mut prev_dc_2[k]);
                }
                HuffmanEncoder::encode_block(
                    &mut expected,
                    &block,
                    &mut prev_dc[k],
                    &tables.dc[k],
                    &tables.ac[k],
                );
            }
            batch.flush(&mut writer);
            writer.flush();
            expected.flush();
            assert_same(&writer.into_vec(), &expected.into_vec(), tables.name);
        }
    }

    /// Between batches the writer may be used for something else, here for
    /// what a restart marker needs.
    #[test]
    fn a_batch_continues_where_the_writer_stands() {
        for tables in &all_tables() {
            let mut random: Random = Random(11);
            let mut expected: BitWriter = BitWriter::new(64);
            let mut writer: BitWriter = BitWriter::new(64);
            let mut batch: BlockBatch = BlockBatch::new(tables.batch());
            for marker in 0..if cfg!(miri) { 3 } else { 500 } {
                let (mut prev_dc, mut prev_dc_2): (i16, i16) = (0, 0);
                for _ in 0..random.below(BLOCKS + 1) {
                    let block: [i16; 64] = random_block(&mut random);
                    batch.push(&block, Plane::Luma, &mut prev_dc_2);
                    HuffmanEncoder::encode_block(
                        &mut expected,
                        &block,
                        &mut prev_dc,
                        &tables.dc[0],
                        &tables.ac[0],
                    );
                }
                batch.flush(&mut writer);
                for writer in [&mut writer, &mut expected] {
                    if marker % 3 == 0 {
                        writer.put_bits(0x5A5, 11);
                    } else {
                        writer.flush_restart();
                        writer.write_restart_marker(marker as u8);
                    }
                }
            }
            writer.flush();
            expected.flush();
            assert_same(&writer.into_vec(), &expected.into_vec(), tables.name);
        }
    }

    /// The kernel reads the samples through a raw pointer, so its own check
    /// is all that stops a block that ends one sample behind them.
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        feature = "simd",
        feature = "std"
    ))]
    #[test]
    fn a_block_that_ends_outside_the_samples_is_refused() {
        fn accepted<const H: usize, const V: usize>(stride: usize, missing: usize) -> bool {
            let samples: Vec<u8> = vec![0; (8 * V - 1) * stride + 8 * H - missing];
            std::panic::catch_unwind(|| {
                let quant: neon::StagingQuant =
                    neon::StagingQuant::new(&[8; 64]).expect("small steps");
                BlockBatch::new(BatchTables::Standard).push_samples::<H, V>(
                    &samples,
                    stride,
                    &quant,
                    Plane::Luma,
                    &mut 0,
                );
            })
            .is_ok()
        }
        for stride in [16, 17, 64] {
            assert!(accepted::<1, 1>(stride, 0) && !accepted::<1, 1>(stride, 1));
            assert!(accepted::<2, 1>(stride, 0) && !accepted::<2, 1>(stride, 1));
            assert!(accepted::<2, 2>(stride, 0) && !accepted::<2, 2>(stride, 1));
        }
    }
}

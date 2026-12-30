//! Runs of whole MCUs of a sequential Huffman scan, read with [`PairTables`].
//!
//! [`BitReader`] and [`super::entropy::McuDecoder`] take one symbol at a time
//! and know every case: markers, fill bytes, codes that no table holds,
//! coefficients behind the end of a block, data that runs out. [`McuRuns`] knows
//! only the usual one and stops in front of any MCU that is not usual, as if it
//! had not looked at it; the caller then takes that MCU the other way. So
//! whatever the two could disagree about is decided by the older decoder alone.
//!
//! What makes the usual case fast:
//! * the zeros behind `0xFF` are taken out for some thousand bytes at once,
//!   so a refill is a load, a shift and an addition;
//! * an entry says up to two coefficients and the end of the block, and three
//!   lookups follow each refill;
//! * one subtraction counts bits and places, and its borrow tells every end of
//!   a block and everything unusual;
//! * MCUs that only repeat the DC values before them, as in areas of one colour,
//!   are known by their bits and passed together ([`Repeat`]).
//!
//! The refill is the one of F. Giesen, "Reading bits in far too many ways"
//! (part 2, 2018,
//! <https://fgiesen.wordpress.com/2018/02/20/reading-bits-in-far-too-many-ways-part-2/>).
//! Removing the stuffed zeros first, for a window of the data, and going on
//! without a branch where nothing is unusual was learnt from lamelle-jpeg
//! (<https://github.com/AzAvalon/lamelle-jpeg>). The code is this library's own.

use super::bitstream::{BitReader, ReaderPlace};
use super::pair_tables::{PairTables, AC_BITS, CLOSER, DC_BITS, END, PLACES};
use crate::common::error::Result;

/// The most blocks that an MCU of a valid file has (T.81 B.2.3).
pub(crate) const MOST_BLOCKS: usize = 10;

/// Bytes of the scan without the zeros that follow `0xFF` there.
struct Window {
    /// Eight more than [`Window::SIZE`], for a word that begins at the last one
    bytes: [u8; Window::SIZE + 8],
    /// How many of them are the scan's. Those behind are left from before.
    end: usize,
    /// Position in the data behind them
    data_end: usize,
    /// No more bytes follow that a window can hold: the data ends there, or
    /// there is a marker or a run of `0xFF`.
    is_last: bool,
    /// A byte of the window and its position in the data
    known: (usize, usize),
}

impl Window {
    /// A power of two, so that a mask bounds the index of a load.
    const SIZE: usize = 4096;

    /// The word that begins at byte `at`, which is below [`Self::SIZE`].
    #[inline(always)]
    fn load(&self, at: usize) -> u64 {
        let start: usize = at & (Self::SIZE - 1);
        match self.bytes[start..start + 8].first_chunk() {
            Some(bytes) => u64::from_be_bytes(*bytes),
            None => 0,
        }
    }

    /// Whether fewer than `count` bytes are left although more could follow.
    #[inline(always)]
    fn is_short_of(&self, at: usize, count: usize) -> bool {
        at + count > self.end && !self.is_last
    }

    /// Position in the data of byte `at`, which is not in front of the byte
    /// that was asked for last.
    fn position(&mut self, at: usize) -> usize {
        let (from, position) = self.known;
        // Every 0xFF has a zero behind it in the data.
        let stuffed: usize = count_ff(&self.bytes[from..at]);
        self.known = (at, position + (at - from) + stuffed);
        self.known.1
    }

    /// The other way round: the byte that has this `position` in `data`. `None`
    /// if the window ends in front of it or it is not one of the scan's bytes.
    fn index_of(&self, data: &[u8], position: usize) -> Option<usize> {
        let (from, known) = self.known;
        let between: &[u8] = data.get(known..position)?;
        if position > self.data_end || between.last() == Some(&0xFF) {
            return None;
        }
        Some(from + between.len() - count_ff(between))
    }

    /// Moves the bytes from `cursor` on to the front and fills up behind them.
    #[cold]
    #[inline(never)]
    fn fill(&mut self, data: &[u8], cursor: &mut Cursor) {
        cursor.forget_behind(self.end);
        let at: usize = core::mem::take(&mut cursor.at);
        self.known = (0, self.position(at));
        self.bytes.copy_within(at..self.end, 0);
        let (mut to, mut from) = (self.end - at, self.data_end);
        while to + 8 <= Self::SIZE {
            let Some(next) = data.get(from..from + 9) else {
                // The last bytes of the data
                while to < Self::SIZE {
                    let stuffed: usize = match data.get(from..) {
                        Some([0xFF, 0, ..]) => 1,
                        Some([0xFF, ..]) | Some([]) | None => {
                            self.is_last = true;
                            break;
                        }
                        Some(_) => 0,
                    };
                    self.bytes[to] = data[from];
                    to += 1;
                    from += 1 + stuffed;
                }
                break;
            };
            let word: [u8; 8] = [
                next[0], next[1], next[2], next[3], next[4], next[5], next[6], next[7],
            ];
            self.bytes[to..to + 8].copy_from_slice(&word);
            let word: u64 = u64::from_le_bytes(word);
            // The high bit of each byte that is 0xFF, and perhaps of bytes
            // behind one: the lowest bit that is set is right (a borrow goes
            // up only).
            let found: u64 =
                (!word).wrapping_sub(0x0101_0101_0101_0101) & word & 0x8080_8080_8080_8080;
            if found == 0 {
                to += 8;
                from += 8;
                continue;
            }
            let index: usize = found.trailing_zeros() as usize / 8;
            if next[index + 1] != 0 {
                to += index;
                from += index;
                self.is_last = true;
                break;
            }
            to += index + 1;
            from += index + 2;
        }
        self.end = to;
        self.data_end = from;
    }
}

/// How many of `bytes` are `0xFF`. Counted in bytes, which vectors do well.
fn count_ff(bytes: &[u8]) -> usize {
    let count = |bytes: &[u8]| -> u8 {
        let add = |count: u8, &byte: &u8| count + u8::from(byte == 0xFF);
        bytes.iter().fold(0, add)
    };
    bytes.chunks(255).map(|part| usize::from(count(part))).sum()
}

/// Where the next bits are.
#[derive(Clone, Copy)]
struct Cursor {
    /// The next bits, from the top. Behind the valid ones are zeros or bits
    /// that follow them.
    word: u64,
    /// How many of them count, at most 63
    valid: u32,
    /// The first byte of the window that does not count in `word`
    at: usize,
}

impl Cursor {
    /// Loads whole bytes until 56 to 63 bits count.
    #[inline(always)]
    fn refill(&mut self, window: &Window) {
        self.word |= window.load(self.at) >> (self.valid & 63);
        self.at += ((self.valid ^ 63) >> 3 & 7) as usize;
        self.valid |= 56;
    }

    /// Takes back the bytes that were loaded from behind the window's `end`.
    fn forget_behind(&mut self, end: usize) {
        let behind: usize = self.at.saturating_sub(end);
        self.at -= behind;
        self.valid -= 8 * behind as u32;
        self.word = match self.valid {
            0 => 0,
            valid => self.word >> (64 - valid) << (64 - valid),
        };
    }

    /// Whether bits from behind the window's `end` were taken for the scan's.
    #[inline(always)]
    fn is_beyond(&self, end: usize) -> bool {
        self.at > end && (self.valid as usize) < (self.at - end) * 8
    }
}

/// One block of an MCU: the tables that code it, and the component whose DC
/// value it goes on from.
#[derive(Clone, Copy)]
pub(crate) struct RunBlock<'t> {
    pub(crate) tables: &'t PairTables,
    pub(crate) component: usize,
}

/// The bits of an MCU of which each block has the DC value before it and
/// nothing else.
#[derive(Clone, Copy)]
struct Repeat {
    /// From the top
    code: u64,
    /// At most the 56 that count after a refill
    bits: u32,
}

impl Repeat {
    /// `None` if a table has no such code or the MCU is too long.
    fn new(plan: &[RunBlock<'_>]) -> Option<Self> {
        let mut repeat = Self { code: 0, bits: 0 };
        for block in plan {
            let (code, bits) = block.tables.repeat;
            repeat.bits += bits;
            if bits == 0 || repeat.bits > 56 {
                return None;
            }
            repeat.code |= u64::from(code) << (64 - repeat.bits);
        }
        (repeat.bits > 0).then_some(repeat)
    }

    /// Whether such an MCU comes next, as far as the bits in `cursor` tell. Only
    /// for one that was just refilled is the answer always right.
    #[inline(always)]
    fn is_next(self, cursor: &Cursor) -> bool {
        (cursor.word ^ self.code) >> (64 - self.bits) == 0
    }

    /// Passes up to `most` such MCUs, as far as the window reaches, and says how
    /// many.
    #[inline(never)]
    fn pass(self, window: &Window, cursor: &mut Cursor, most: usize) -> usize {
        let mut count: usize = 0;
        let mut next: Cursor = *cursor;
        while count < most {
            next.refill(window);
            if !self.is_next(&next) {
                break;
            }
            next.word <<= self.bits;
            next.valid -= self.bits;
            if next.is_beyond(window.end) {
                break;
            }
            *cursor = next;
            count += 1;
        }
        count
    }
}

/// What [`McuRuns::run`] hands out.
pub(crate) enum Decoded<'r> {
    /// An MCU: its blocks in natural order, and for each the place in scan order
    /// of its last coefficient or a later one. Where that is 0, only the first
    /// value of the block counts: it has no AC coefficients, and the other
    /// values are left from before.
    Mcu(&'r [[i16; 64]], &'r [u8]),
    /// So many MCUs whose blocks have no coefficient but the DC value of their
    /// component, which is given.
    Repeated(usize, &'r [i16; 4]),
}

/// Who gets what [`McuRuns::run`] decodes.
pub(crate) trait TakeDecoded {
    /// `first`: which one of the run's MCUs it is, or the first of them. A run
    /// calls this for every MCU: `#[inline(always)]` where time counts.
    fn take(&mut self, first: usize, decoded: Decoded<'_>) -> Result<()>;
}

/// Decodes one MCU into `blocks`, in natural order.
///
/// `lasts` gets the place in scan order of each block's last coefficient, or a
/// later one. Where it is 0, only the DC value is set and the rest of the block
/// is left from before.
///
/// `false` if there is something unusual; then nothing of the results counts,
/// and `cursor.at` tells how far was read. Bits from behind the end of the
/// window look usual: the caller has to ask [`Cursor::is_beyond`].
#[inline(always)]
fn decode_mcu(
    window: &Window,
    plan: &[RunBlock<'_>],
    cursor: &mut Cursor,
    predictors: &mut [i16; 4],
    blocks: &mut [[i16; 64]],
    lasts: &mut [u8],
) -> bool {
    let Cursor {
        mut word,
        valid,
        mut at,
    } = *cursor;
    // Bits 0 to 7: the valid bits of `word`. Bits 8 to 23: ones, from which the
    // second field of `Entry::head` is taken for nothing. Bits 24 to 31: how
    // many places of the block are left, less one. A negative number of places
    // is a borrow of the whole word.
    let mut state: u32 = valid;
    let mut next: u64 = window.load(at);
    macro_rules! refill {
        () => {
            // Fills `word` up to 56 to 63 valid bits.
            word |= next >> (state & 63);
            at += ((state ^ 63) >> 3 & 7) as usize;
            state |= 0xFF_FF00 | 56;
            next = window.load(at);
        };
    }
    for ((block, coeffs), last) in plan.iter().zip(blocks.iter_mut()).zip(lasts.iter_mut()) {
        let tables: &PairTables = block.tables;
        state = state & 255 | 63 << PLACES;
        *last = 'block: {
            // Puts the coefficients of `$entry` into the block and passes its
            // bits; `$unusual` if it is more than the block has room for, or
            // `CLOSER`.
            macro_rules! enter {
                ($entry:ident, $unusual:expr) => {
                    let head: u32 = $entry.head();
                    // The number that its bits make
                    let number: u64 = word >> (head.wrapping_neg() & 63);
                    let value: i16 = (number as u16).wrapping_add($entry.base()) as i16;
                    let (new_state, is_over) = state.overflowing_sub(head);
                    if is_over {
                        let (places, room): (u32, u32) = (head >> PLACES, state >> PLACES);
                        if places.wrapping_sub(END) <= room {
                            // The usual end of a block
                            let left: usize = (room + END - places) as usize;
                            coeffs[tables.order[(left & 255) + $entry.gap()] as usize] =
                                $entry.first();
                            coeffs[tables.order[left & 255] as usize] = value;
                            word <<= head & 63;
                            state = (state & 255) - (head & 255);
                            break 'block 62u8.wrapping_sub(left as u8);
                        }
                        $unusual;
                    } else {
                        let left: usize = (new_state >> PLACES) as usize;
                        coeffs[tables.order[left + $entry.gap()] as usize] = $entry.first();
                        coeffs[tables.order[left] as usize] = value;
                        word <<= head & 63;
                        state = new_state;
                    }
                };
            }
            // For an entry that goes on behind the last place of the block, or
            // ends it there: either its last coefficient has that place, or
            // only its first symbol belongs to the block.
            macro_rules! enter_rest {
                ($entry:ident, $go_on:expr) => {{
                    let head: u32 = $entry.head();
                    let (places, room): (u32, u32) = (head >> PLACES, state >> PLACES);
                    if places == room + 1 {
                        let number: u64 = word >> (head.wrapping_neg() & 63);
                        // (The first coefficient, if there is one, `gap` places
                        // in front of the last.)
                        coeffs[tables.order[(255 + $entry.gap()) & 255] as usize] = $entry.first();
                        coeffs[63] = (number as u16).wrapping_add($entry.base()) as i16;
                        word <<= head & 63;
                        state = (state & 255) - (head & 255);
                        break 'block 63;
                    }
                    let first: u32 = (places & 63).wrapping_sub($entry.gap() as u32);
                    if places >= CLOSER || first > room + 1 {
                        cursor.at = at;
                        return false;
                    }
                    let bits: u32 = head >> 8 & 63;
                    let left: u32 = room.wrapping_sub(first) & 255;
                    coeffs[tables.order[left as usize] as usize] = $entry.first();
                    word <<= bits;
                    if first == room + 1 {
                        state = (state & 255) - bits;
                        break 'block 63;
                    }
                    state -= first << PLACES | bits;
                    $go_on;
                }};
            }
            // The next symbols. `$is_third`: two lookups came before since the
            // refill, so a code of more bits than an index has needs another.
            // `$go_on`: what follows if not the next lookup.
            macro_rules! lookup {
                ($table:ident, $index_bits:ident, $is_third:literal, $go_on:expr) => {
                    let entry = &tables.$table[(word >> (64 - $index_bits)) as usize];
                    enter!(entry, {
                        let head: u32 = entry.head();
                        if head >> PLACES < CLOSER {
                            enter_rest!(entry, $go_on);
                        }
                        // Behind a refill and one lookup there are 38 bits, and
                        // the longest symbol has 31.
                        if $is_third {
                            refill!();
                        }
                        let more: u64 = word << $index_bits >> (head.wrapping_neg() & 63);
                        let index: usize = usize::from(entry.base()) + more as usize;
                        let entry = &tables.long[index & (tables.long.len() - 1)];
                        enter!(entry, enter_rest!(entry, $go_on));
                        $go_on;
                    });
                };
            }

            refill!();
            'first: {
                let entry = &tables.dc[(word >> (64 - DC_BITS)) as usize];
                let head: u32 = entry.head();
                if head >> PLACES == END + 1 {
                    // The DC value and the end of the block
                    let number: u64 = word >> (head.wrapping_neg() & 63);
                    coeffs[0] = (number as u16).wrapping_add(entry.base()) as i16;
                    word <<= head & 63;
                    state = (state & 255) - (head & 255);
                    break 'block 0;
                }
                *coeffs = [0; 64];
                lookup!(dc, DC_BITS, false, break 'first);
                lookup!(ac, AC_BITS, false, break 'first);
                lookup!(ac, AC_BITS, true, break 'first);
            }
            loop {
                refill!();
                lookup!(ac, AC_BITS, false, continue);
                lookup!(ac, AC_BITS, false, continue);
                lookup!(ac, AC_BITS, true, continue);
            }
        };
        // As `McuDecoder::predict_dc`
        let predictor: &mut i16 = &mut predictors[block.component & 3];
        *predictor = predictor.wrapping_add(coeffs[0]);
        coeffs[0] = *predictor;
    }
    *cursor = Cursor {
        word,
        valid: state & 255,
        at,
    };
    true
}

/// What stays from one run of a scan to the next: the window, which serves the
/// next run if the reader still stands somewhere in it.
pub(crate) struct McuRuns {
    window: Window,
    blocks: [[i16; 64]; MOST_BLOCKS],
    lasts: [u8; MOST_BLOCKS],
}

impl McuRuns {
    /// For the data of one scan.
    pub(crate) const fn new() -> Self {
        Self {
            window: Window {
                bytes: [0; Window::SIZE + 8],
                end: 0,
                data_end: 0,
                is_last: false,
                known: (0, 0),
            },
            blocks: [[0; 64]; MOST_BLOCKS],
            lasts: [0; MOST_BLOCKS],
        }
    }

    /// Decodes up to `most` MCUs and moves `reader` and the DC `predictors`
    /// behind them. Returns how many it decoded: fewer if the next one is
    /// unusual or not there as a whole.
    ///
    /// `sink` gets them, one or several at once.
    #[inline(always)]
    pub(crate) fn run(
        &mut self,
        reader: &mut BitReader<'_>,
        predictors: &mut [i16; 4],
        plan: &[RunBlock<'_>],
        most: usize,
        sink: &mut impl TakeDecoded,
    ) -> Result<usize> {
        let Some(place) = reader.place() else {
            return Ok(0);
        };
        let (Some(blocks), Some(lasts)) = (
            self.blocks.get_mut(..plan.len()),
            self.lasts.get_mut(..plan.len()),
        ) else {
            return Ok(0);
        };
        let window: &mut Window = &mut self.window;
        let data: &[u8] = reader.data();
        let at: usize = window.index_of(data, place.pos).unwrap_or_else(|| {
            window.end = 0;
            window.data_end = place.pos;
            window.is_last = false;
            window.known = (0, place.pos);
            0
        });
        let mut cursor = Cursor {
            word: place.word,
            valid: place.valid,
            at,
        };
        let repeat: Option<Repeat> = Repeat::new(plan);
        // More than nearly every MCU has. One that has more is noticed at its
        // end and gets another chance.
        let enough: usize = 128 * plan.len();
        let mut done: usize = 0;
        while done < most {
            if window.is_short_of(cursor.at, enough) {
                window.fill(data, &mut cursor);
            }
            let repeated: usize = match repeat {
                Some(repeat) if repeat.is_next(&cursor) => {
                    repeat.pass(window, &mut cursor, most - done)
                }
                _ => 0,
            };
            let (count, decoded): (usize, Decoded<'_>) = if repeated > 0 {
                (repeated, Decoded::Repeated(repeated, predictors))
            } else {
                let before: (Cursor, [i16; 4]) = (cursor, *predictors);
                let is_usual: bool =
                    decode_mcu(window, plan, &mut cursor, predictors, blocks, lasts);
                if !is_usual || cursor.is_beyond(window.end) {
                    // Bytes from behind the window's end may be what is unusual.
                    let is_certain: bool = cursor.at <= window.end;
                    (cursor, *predictors) = before;
                    if is_certain || window.is_last || cursor.at == 0 {
                        break;
                    }
                    window.fill(data, &mut cursor);
                    continue;
                }
                (1, Decoded::Mcu(blocks, lasts))
            };
            sink.take(done, decoded)?;
            done += count;
        }
        if done > 0 {
            cursor.forget_behind(window.end);
            reader.go_on_at(ReaderPlace {
                word: cursor.word,
                valid: cursor.valid,
                pos: window.position(cursor.at),
            });
        }
        Ok(done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::huffman_table::HuffmanTable;
    use crate::common::quant_table::ZIGZAG_ORDER;
    use crate::decode::entropy::McuDecoder;
    use crate::decode::random_scan_tests::{damage, Random, Scan, Writer};
    use alloc::format;
    use alloc::vec::Vec;

    impl<F: FnMut(usize, Decoded<'_>) -> Result<()>> TakeDecoded for F {
        fn take(&mut self, first: usize, decoded: Decoded<'_>) -> Result<()> {
            self(first, decoded)
        }
    }

    /// What the decoder of single symbols makes of a block, and whether the data
    /// had run out by then.
    type Outcome = (Option<[i16; 64]>, bool);

    fn by_symbols(
        scan: &Scan,
        reader: &mut BitReader<'_>,
        decoder: &mut McuDecoder,
        block: usize,
    ) -> Outcome {
        let (dc, ac): (&HuffmanTable, &HuffmanTable) = scan.tables(block);
        let mut coefficients = [0i16; 64];
        let result = decoder.decode_block(reader, scan.unit[block], dc, ac, &mut coefficients);
        (
            result.ok().map(|()| coefficients),
            reader.insufficient_data(),
        )
    }

    /// Decodes `mcus` MCUs of `bytes` one symbol at a time, and again with runs,
    /// where the decoder of single symbols takes the MCUs that a run stops at.
    /// Returns how many came from runs, and how many of them as repeated ones.
    fn compare(
        scan: &Scan,
        bytes: &[u8],
        mcus: usize,
        random: &mut Random,
        what: &str,
    ) -> [usize; 2] {
        let size: usize = scan.unit.len();
        let mut reader = BitReader::new(bytes);
        let mut decoder = McuDecoder::new(2);
        let expected: Vec<Outcome> = (0..mcus * size)
            .map(|block| by_symbols(scan, &mut reader, &mut decoder, block % size))
            .collect();

        let mut tables: Vec<PairTables> = Vec::new();
        for pair in scan.codes.chunks_exact(2) {
            if !PairTables::add_to(&mut tables, &pair[0].table, &pair[1].table) {
                return [0; 2];
            }
        }
        let plan: Vec<RunBlock<'_>> = scan
            .unit
            .iter()
            .map(|&pair| RunBlock {
                tables: &tables[pair],
                component: pair,
            })
            .collect();
        let mut runs = McuRuns::new();
        let mut reader = BitReader::new(bytes);
        let mut decoder = McuDecoder::new(2);
        let (mut done, mut from_runs, mut repeated): (usize, usize, usize) = (0, 0, 0);
        while done < mcus {
            let longest: usize = [40, 3000][random.below(2)];
            let most: usize = (1 + random.below(longest)).min(mcus - done);
            let mut taken: usize = 0;
            let mut take = |mcu: usize, decoded: Decoded<'_>| -> Result<()> {
                assert_eq!(mcu, taken, "{what}");
                let expected = &expected[(done + mcu) * size..];
                match decoded {
                    Decoded::Mcu(blocks, lasts) => {
                        assert_eq!((blocks.len(), lasts.len()), (size, size));
                        taken += 1;
                        for (i, ((block, &last), expected)) in
                            blocks.iter().zip(lasts).zip(expected).enumerate()
                        {
                            let mut found: [i16; 64] = *block;
                            if last == 0 {
                                found[1..].fill(0);
                            }
                            let behind = &ZIGZAG_ORDER[usize::from(last) + 1..];
                            assert!(
                                behind.iter().all(|&place| found[place] == 0),
                                "{what}: last"
                            );
                            assert_eq!(
                                &(Some(found), false),
                                expected,
                                "{what}: block {i} of MCU {}",
                                done + mcu
                            );
                        }
                    }
                    Decoded::Repeated(count, values) => {
                        assert!(count > 0 && mcu + count <= most, "{what}");
                        taken += count;
                        repeated += count;
                        for (i, expected) in expected[..count * size].iter().enumerate() {
                            let mut found: [i16; 64] = [0; 64];
                            found[0] = values[scan.unit[i % size]];
                            assert_eq!(
                                &(Some(found), false),
                                expected,
                                "{what}: block {i} behind MCU {}",
                                done + mcu
                            );
                        }
                    }
                }
                Ok(())
            };
            let count: usize = runs
                .run(&mut reader, decoder.predictors(), &plan, most, &mut take)
                .unwrap();
            assert_eq!(count, taken, "{what}");
            done += count;
            from_runs += count;
            // Sometimes also where a run was asked for no more
            if count < most || (random.one_in(8) && done < mcus) {
                for block in 0..size {
                    let found: Outcome = by_symbols(scan, &mut reader, &mut decoder, block);
                    let expected: &Outcome = &expected[done * size + block];
                    assert_eq!(&found, expected, "{what}: block {block} of MCU {done}");
                }
                done += 1;
            }
        }
        [from_runs, repeated]
    }

    /// Sound and damaged segments over random tables: whatever a run hands out
    /// is what the decoder of single symbols finds, and either goes on where the
    /// other one stopped.
    #[test]
    fn runs_equal_the_decoder_of_single_symbols() {
        let mut random = Random(1);
        let (count, sizes): (usize, [usize; 3]) = if cfg!(miri) {
            (2, [8, 20, 60])
        } else {
            (600, [8, 300, 6000])
        };
        let (mut from_runs, mut repeated, mut others): (usize, usize, usize) = (0, 0, 0);
        for i in 0..count {
            let most_blocks: usize = sizes[random.below(3)];
            let has_overruns: bool = random.one_in(4);
            let scan = Scan::random(&mut random, most_blocks, has_overruns);
            let [runs, repeats]: [usize; 2] = compare(
                &scan,
                &scan.bytes,
                scan.mcus,
                &mut random,
                &format!("scan {i}"),
            );
            if !has_overruns {
                from_runs += runs;
                repeated += repeats;
                others += scan.mcus - runs;
            }
            for _ in 0..4 {
                let mut bytes: Vec<u8> = scan.bytes.clone();
                let how: &str = damage(&mut random, &mut bytes, 0);
                let what = format!("scan {i} ({how})");
                compare(&scan, &bytes, scan.mcus + 2, &mut random, &what);
            }
        }
        // `compare` gives one MCU in some 160 to the other decoder on purpose.
        // (The few scans under Miri say nothing about shares.)
        assert!(
            cfg!(miri) || (from_runs > 30 * others && repeated > from_runs / 20),
            "{from_runs} from runs, {repeated} of them repeated, {others} not"
        );
    }

    /// Every MCU of a segment comes from a run, up to the last bit, whatever
    /// fills the last byte and whatever stands behind the segment.
    #[test]
    fn a_segment_is_read_to_its_last_bit() {
        let [dc, _, ac, _] = crate::common::huffman_table::std_huffman_tables();
        let tables: &PairTables = PairTables::of_annex_k(dc, ac).unwrap();
        let plan = [RunBlock {
            tables,
            component: 0,
        }];
        for mcus in 1..40 {
            for behind in [
                &[][..],
                &[0xFF],
                &[0xFF, 0xD9],
                &[0xFF, 0xFF, 0xD0, 1, 2, 3],
                &[0xFF; 20],
            ] {
                // A DC difference of 1 (010 1) and the end of the block (1010),
                // and sometimes half an MCU
                let mut writer = Writer::default();
                for _ in 0..mcus {
                    writer.put(0b0101_1010, 8);
                }
                let rest: &[u8] = [&[][..], &[0b0101_1111]][mcus % 2];
                let mut data: Vec<u8> = writer.bytes;
                data.extend(rest);
                data.extend(behind);
                let mut runs = McuRuns::new();
                let mut reader = BitReader::new(&data);
                let mut predictors = [0i16; 4];
                let mut values: Vec<i16> = Vec::new();
                let mut take = |_: usize, decoded: Decoded<'_>| -> Result<()> {
                    let Decoded::Mcu(blocks, lasts) = decoded else {
                        panic!("no difference of 0 was coded");
                    };
                    assert_eq!(lasts, [0]);
                    values.push(blocks[0][0]);
                    Ok(())
                };
                let count: usize = runs
                    .run(&mut reader, &mut predictors, &plan, 100, &mut take)
                    .unwrap();
                assert_eq!(count, mcus, "{behind:?}");
                assert!(values.iter().copied().eq(1..=mcus as i16));
                assert_eq!(predictors, [mcus as i16, 0, 0, 0]);
                // The reader stands in front of the rest.
                assert_eq!(
                    reader.read_bits(8),
                    u16::from(rest.first().copied().unwrap_or(0))
                );
            }
        }
    }

    /// The word-wise fill of the window gives the bytes that one byte at a time
    /// gives, and finds the position of each.
    #[test]
    fn a_window_holds_the_bytes_without_stuffing() {
        let mut random = Random(3);
        for _ in 0..if cfg!(miri) { 5 } else { 3000 } {
            let density: usize = [1, 2, 5, 40, 1000][random.below(5)];
            let most: usize = [40, 9000][random.below(2)];
            let length: usize = random.below(most);
            let is_all_stuffed: bool = random.one_in(20);
            let data: Vec<u8> = (0..length)
                .map(|at| match (random.one_in(density), random.below(30)) {
                    _ if is_all_stuffed => [0xFF, 0][at % 2],
                    (true, 0) => 0xD0,
                    (true, 1..=14) => 0xFF,
                    (true, _) => 0,
                    _ => random.next() as u8,
                })
                .collect();
            // Each byte of the segment and the position behind it
            let mut expected: Vec<(u8, usize)> = Vec::new();
            let mut at: usize = 0;
            while at < data.len() {
                let byte: u8 = data[at];
                if byte == 0xFF && data.get(at + 1) != Some(&0) {
                    break;
                }
                at += 1 + usize::from(byte == 0xFF);
                expected.push((byte, at));
            }
            let McuRuns { mut window, .. } = McuRuns::new();
            let mut cursor = Cursor {
                word: 0,
                valid: 0,
                at: 0,
            };
            let mut begin: usize = 0;
            loop {
                window.fill(&data, &mut cursor);
                let held = &expected[begin..begin + window.end];
                assert!(window.bytes[..window.end]
                    .iter()
                    .eq(held.iter().map(|(byte, _)| byte)));
                assert_eq!(window.is_last, begin + window.end == expected.len());
                // Where each byte begins in the data, and back
                for _ in 0..8 {
                    let at: usize = random.below(window.end + 1);
                    let position: usize = match begin + at {
                        0 => 0,
                        count => expected[count - 1].1,
                    };
                    assert_eq!(window.index_of(&data, position), Some(at));
                    if at < window.end && held[at].0 == 0xFF {
                        assert_eq!(window.index_of(&data, position + 1), None);
                    }
                }
                assert_eq!(window.index_of(&data, window.data_end + 1), None);
                if window.is_last {
                    break;
                }
                assert!(window.end > Window::SIZE - 8);
                let step: usize = 1 + random.below(window.end);
                let middle: usize = random.below(step + 1);
                for at in [middle, step] {
                    if begin + at > 0 {
                        let position: usize = expected[begin + at - 1].1;
                        assert_eq!(window.position(at), position);
                        assert_eq!(window.index_of(&data, position), Some(at));
                    }
                }
                begin += step;
                cursor.at = step;
            }
        }
    }
}

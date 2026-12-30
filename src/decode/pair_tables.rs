//! Huffman tables that answer for up to two coefficients, and for the end of
//! the block behind them, with one lookup.
//!
//! Most codes of a picture are much shorter than the index of a table, so the
//! bits of one index often hold the next symbol too, and the end of the block.
//! [`HuffmanTable`] answers for the first symbol and leaves the bits of its
//! magnitude to its caller. A [`PairTables`] entry says at once how many bits
//! all of its symbols have, how far they go in the block, and what the
//! coefficients are.
//!
//! None of these ideas is new. Entries for two symbols and the end of the
//! block: lamelle-jpeg (<https://github.com/AzAvalon/lamelle-jpeg>) and Bun's
//! JPEG decoder (<https://github.com/oven-sh/bun/pull/49024>). The value of a
//! coefficient in the entry: stb_image and zune-jpeg
//! (<https://github.com/etemesi254/zune-image>). The code is this library's own.

use crate::common::huffman_table::{made_std_huffman_tables, HuffmanTable, OnceBox};
use crate::common::quant_table::ZIGZAG_ORDER;
use alloc::vec::Vec;

/// Index bits of the first lookup of a block, which begins with its DC code.
pub(super) const DC_BITS: u32 = 9;
/// Index bits of every other lookup. With 11 bits the entropy decoder needed
/// 1 to 2% fewer cycles on photos, for tables of twice the size.
pub(super) const AC_BITS: u32 = 10;
/// The most bits that the symbols of an entry have, if the index tells them.
/// Three such entries fit in the 56 bits that a refill leaves at least.
const MOST_BITS: u32 = 18;
/// Entries for the codes that an index does not tell.
const LONG_ENTRIES: usize = 1024;

/// The bit of [`Entry::head`] from which the places are counted.
pub(super) const PLACES: u32 = 24;
/// Added to the places of an entry behind which the block ends.
pub(super) const END: u32 = 64;
/// Instead of places: the index does not tell the code, see [`PairTables::long`].
pub(super) const CLOSER: u32 = 128;

/// The symbols that begin with the index of the entry.
///
/// * `head`: in bits 0 to 7, how many bits all of its symbols have; in bits 8
///   to 15, how many the first one has; in bits 24 to 31, how many places it
///   goes on in the block, to its last coefficient, plus [`END`] or [`CLOSER`].
/// * `base`: the value of its last coefficient less the number that all of its
///   bits make. One entry serves all values with the same code and sign.
/// * `gap`: how many places its first coefficient comes before its last one,
///   and `first`: the value of the first. (0 and 0 if there is one only.)
///
/// x86-64 takes the fields as operands from memory, so each has an address of
/// its own there. On Arm, one load for all of them and shifts were 3 to 7%
/// faster (Apple M2).
#[cfg(not(target_arch = "aarch64"))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C, align(8))]
pub(super) struct Entry {
    head: u32,
    base: u16,
    gap: u8,
    first: i8,
}

#[cfg(not(target_arch = "aarch64"))]
impl Entry {
    const fn new(head: u32, base: u16, gap: u8, first: i8) -> Self {
        Self {
            head,
            base,
            gap,
            first,
        }
    }
    #[inline(always)]
    pub(super) fn head(&self) -> u32 {
        self.head
    }
    #[inline(always)]
    pub(super) fn base(&self) -> u16 {
        self.base
    }
    #[inline(always)]
    pub(super) fn gap(&self) -> usize {
        usize::from(self.gap)
    }
    #[inline(always)]
    pub(super) fn first(&self) -> i16 {
        i16::from(self.first)
    }
}

/// The symbols that begin with the index of the entry, in one word: from the
/// lowest bit on, `head` (how many bits all of its symbols have in bits 0 to 7,
/// how many the first one has in bits 8 to 15, and in bits 24 to 31 how many
/// places it goes on in the block, to its last coefficient, plus [`END`] or
/// [`CLOSER`]), 16 bits `base` (the value of its last coefficient less the
/// number that all of its bits make: one entry serves all values with the same
/// code and sign), 8 bits `gap` (how many places its first coefficient comes
/// before its last one) and 8 bits `first` (the value of the first; 0 and 0 if
/// there is one only).
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Entry(u64);

#[cfg(target_arch = "aarch64")]
impl Entry {
    const fn new(head: u32, base: u16, gap: u8, first: i8) -> Self {
        Self(head as u64 | (base as u64) << 32 | (gap as u64) << 48 | (first as u8 as u64) << 56)
    }
    #[inline(always)]
    pub(super) fn head(&self) -> u32 {
        self.0 as u32
    }
    #[inline(always)]
    pub(super) fn base(&self) -> u16 {
        (self.0 >> 32) as u16
    }
    #[inline(always)]
    pub(super) fn gap(&self) -> usize {
        (self.0 >> 48) as usize & 255
    }
    #[inline(always)]
    pub(super) fn first(&self) -> i16 {
        (self.0 as i64 >> 56) as i16
    }
}

/// For what no entry can say (an unknown code, a DC difference of 16 bits): no
/// block has room for so many places, so the reader stops and leaves the MCU to
/// the decoder that takes one symbol at a time. Only in [`PairTables::long`].
const LEAVE: Entry = Entry::new((CLOSER | 127) << PLACES, 0, 0, 0);

/// The same for an index: it leads to the first two entries of
/// [`PairTables::long`], which are always [`LEAVE`].
const NONE: Entry = Entry::new(1 | CLOSER << PLACES, 0, 0, 0);

/// Position of a coefficient in natural order. An enum of the 64 there are, so
/// that `block[place as usize]` needs neither a mask nor a bounds check.
#[derive(Clone, Copy)]
#[repr(u8)]
#[rustfmt::skip]
#[allow(dead_code)] // Made from `PLACE` alone.
pub(super) enum Place {
    P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15,
    P16, P17, P18, P19, P20, P21, P22, P23, P24, P25, P26, P27, P28, P29, P30, P31,
    P32, P33, P34, P35, P36, P37, P38, P39, P40, P41, P42, P43, P44, P45, P46, P47,
    P48, P49, P50, P51, P52, P53, P54, P55, P56, P57, P58, P59, P60, P61, P62, P63,
}

#[rustfmt::skip]
const PLACE: [Place; 64] = {
    use Place::*;
    [
        P0, P1, P2, P3, P4, P5, P6, P7, P8, P9, P10, P11, P12, P13, P14, P15,
        P16, P17, P18, P19, P20, P21, P22, P23, P24, P25, P26, P27, P28, P29, P30, P31,
        P32, P33, P34, P35, P36, P37, P38, P39, P40, P41, P42, P43, P44, P45, P46, P47,
        P48, P49, P50, P51, P52, P53, P54, P55, P56, P57, P58, P59, P60, P61, P62, P63,
    ]
};

/// Where the coefficient stands that `left + 1` others can still follow: the
/// 63rd in scan order for 62, and so on. 512 places, so that the sum of two
/// bytes needs no bounds check; the last coefficient and all that no block has
/// go to the last position.
const ORDER: [Place; 512] = {
    let mut order: [Place; 512] = [Place::P63; 512];
    let mut left: usize = 0;
    while left < 63 {
        order[left] = PLACE[ZIGZAG_ORDER[62 - left]];
        left += 1;
    }
    order
};

/// The symbols of one code with the same sign of their value: all that an
/// entry with one symbol stands for.
#[derive(Clone, Copy)]
struct Symbols {
    code: u16,
    /// Bits of the code, 1 to 16
    length: u8,
    /// Bits of the magnitude behind it, 0 to 15
    size: u8,
    /// How many places it goes on in the block
    places: u8,
    is_negative: bool,
    is_end: bool,
}

impl Symbols {
    const NONE: Self = Self {
        code: 0,
        length: 0,
        size: 0,
        places: 0,
        is_negative: false,
        is_end: false,
    };

    fn bits(&self) -> u32 {
        u32::from(self.length) + u32::from(self.size)
    }

    /// How many bits tell them from all others: the code and the sign, which
    /// is the first bit of the magnitude.
    fn prefix_bits(&self) -> u32 {
        u32::from(self.length) + u32::from(self.size > 0)
    }

    fn prefix(&self) -> usize {
        usize::from(self.code) << u32::from(self.size > 0)
            | usize::from(self.size > 0 && !self.is_negative)
    }

    /// The numbers that their bits make.
    fn numbers(&self) -> core::ops::Range<i32> {
        let free: u32 = self.bits() - self.prefix_bits();
        let first: i32 = (self.prefix() as i32) << free;
        first..first + (1 << free)
    }

    /// Their values less these numbers, the same for all of them (T.81 F.2.2.1,
    /// `EXTEND`).
    fn base(&self) -> i32 {
        let below_zero: i32 = if self.is_negative {
            (1 << self.size) - 1
        } else {
            0
        };
        -(i32::from(self.code) << self.size) - below_zero
    }

    fn entry(&self) -> Entry {
        let end: u32 = if self.is_end { END } else { 0 };
        let places: u32 = u32::from(self.places) + end;
        Entry::new(
            self.bits() | self.bits() << 8 | places << PLACES,
            self.base() as u16,
            0,
            0,
        )
    }
}

/// Room for the entries of codes that an index does not tell.
struct Long<'t> {
    entries: &'t mut [Entry; LONG_ENTRIES],
    used: usize,
}

/// The entries behind one index: where they begin and how many more bits of the
/// scan make their index.
#[derive(Clone, Copy)]
struct Group {
    index: usize,
    start: usize,
    more_bits: u32,
}

/// The symbols of a table that an index tells, in the order of their codes.
struct Short {
    symbols: [Symbols; 512],
    count: usize,
}

impl Short {
    /// Enters the first symbol that each index begins with, alone.
    ///
    /// `None` for a table with more codes of a length than there are, and if
    /// the long codes have no room.
    fn enter(
        table: &HuffmanTable,
        is_dc: bool,
        entries: &mut [Entry],
        long: &mut Long<'_>,
    ) -> Option<Self> {
        let index_bits: u32 = entries.len().trailing_zeros();
        let mut codes = [(0u16, 0u8, 0u8); 256];
        let mut count: usize = 0;
        for (slot, (code, length, symbol)) in codes.iter_mut().zip(table.codes()) {
            if code >> length != 0 {
                return None;
            }
            *slot = (code as u16, length, symbol);
            count += 1;
        }
        let codes = &codes[..count];

        let mut short = Self {
            symbols: [Symbols::NONE; 512],
            count: 0,
        };
        let mut group: Option<Group> = None;
        for (at, &(code, length, symbol)) in codes.iter().enumerate() {
            let (run, size): (u8, u8) = if is_dc {
                (0, symbol)
            } else {
                (symbol >> 4, symbol & 15)
            };
            // A DC difference of 16 bits belongs to lossless files; no such
            // bits follow its code there. There are none of more bits.
            let is_known: bool = size < 16;
            // As in `decode_ac_from`, every size 0 but that of the run of 16
            // zeros ends the block.
            let is_end: bool = !is_dc && size == 0 && run != 15;
            let size: u8 = if is_known { size } else { 0 };
            let symbols = Symbols {
                code,
                length,
                size,
                places: if is_end { 1 } else { run + 1 },
                is_negative: false,
                is_end,
            };
            let negative = Symbols {
                is_negative: true,
                ..symbols
            };
            // In the order of their bits
            let signs: &[Symbols] = if size > 0 {
                &[negative, symbols]
            } else {
                &[symbols]
            };
            for symbols in signs {
                let prefix_bits: u32 = symbols.prefix_bits();
                if prefix_bits <= index_bits && symbols.bits() <= MOST_BITS {
                    let free: u32 = index_bits - prefix_bits;
                    let entry: Entry = if is_known { symbols.entry() } else { NONE };
                    entries[symbols.prefix() << free..][..1 << free].fill(entry);
                    if is_known {
                        *short.symbols.get_mut(short.count)? = *symbols;
                        short.count += 1;
                    }
                    continue;
                }
                let entry: Entry = if is_known { symbols.entry() } else { LEAVE };
                // The indices that begin with it: one, unless it is only the
                // bits of the magnitude that are too many.
                let indices: core::ops::Range<usize> = if prefix_bits <= index_bits {
                    let free: u32 = index_bits - prefix_bits;
                    let first: usize = symbols.prefix() << free;
                    first..first + (1 << free)
                } else {
                    let index: usize = symbols.prefix() >> (prefix_bits - index_bits);
                    index..index + 1
                };
                for index in indices {
                    let group: Group = match group {
                        Some(group) if group.index == index => group,
                        _ => {
                            // Codes grow longer with their value: the last one
                            // that begins with this index is the longest.
                            let begins = |&&(code, length, _): &&(u16, u8, u8)| {
                                let length = u32::from(length);
                                length >= index_bits
                                    && usize::from(code) >> (length - index_bits) == index
                            };
                            let longest: u32 = codes[at..]
                                .iter()
                                .take_while(begins)
                                .last()
                                .map_or(index_bits, |code| u32::from(code.1));
                            // One bit more for the sign
                            let more_bits: u32 = longest + 1 - index_bits;
                            let start: usize = long.used;
                            long.used += 1 << more_bits;
                            if long.used > LONG_ENTRIES {
                                return None;
                            }
                            entries[index] =
                                Entry::new(more_bits | CLOSER << PLACES, start as u16, 0, 0);
                            *group.insert(Group {
                                index,
                                start,
                                more_bits,
                            })
                        }
                    };
                    let room: &mut [Entry] =
                        &mut long.entries[group.start..group.start + (1 << group.more_bits)];
                    if prefix_bits > index_bits {
                        let own_bits: u32 = prefix_bits - index_bits;
                        let free: u32 = group.more_bits - own_bits;
                        let own: usize = symbols.prefix() & ((1 << own_bits) - 1);
                        room[own << free..][..1 << free].fill(entry);
                    } else {
                        room.fill(entry);
                    }
                }
            }
        }
        Some(short)
    }

    /// Enters what an index tells behind its first symbol: the AC symbol of
    /// `seconds` that follows, and the end of the block behind that one.
    fn enter_pairs(&self, seconds: &Self, entries: &mut [Entry]) {
        let index_bits: u32 = entries.len().trailing_zeros();
        let seconds: &[Symbols] = &seconds.symbols[..seconds.count];
        let end: Option<&Symbols> = seconds.iter().find(|symbols| symbols.is_end);
        for first in &self.symbols[..self.count] {
            if first.is_end || first.bits() >= index_bits {
                continue;
            }
            let left: u32 = index_bits - first.bits();
            for number in first.numbers() {
                let Ok(value) = i8::try_from(number + first.base()) else {
                    continue;
                };
                // The indices that begin with this symbol and this value
                let entries: &mut [Entry] = &mut entries[(number as usize) << left..][..1 << left];
                for second in seconds {
                    if u32::from(second.length) > left {
                        break; // They come in the order of their lengths.
                    }
                    let bits: u32 = first.bits() + second.bits();
                    if second.prefix_bits() > left || bits > MOST_BITS {
                        continue;
                    }
                    let head = |bits: u32, places: u32| bits | first.bits() << 8 | places << PLACES;
                    // The bits of both make this and the number of the second.
                    let above: i32 = number << second.bits();
                    let free: u32 = left - second.prefix_bits();
                    let room: &mut [Entry] = &mut entries[second.prefix() << free..][..1 << free];
                    if second.is_end {
                        // The first coefficient is the last one, too.
                        let base: i32 = i32::from(value) - above - i32::from(second.code);
                        let places: u32 = u32::from(first.places) + END;
                        room.fill(Entry::new(head(bits, places), base as u16, 0, value));
                        continue;
                    }
                    let places: u32 = u32::from(first.places) + u32::from(second.places);
                    let base: i32 = second.base() - above;
                    room.fill(Entry::new(
                        head(bits, places),
                        base as u16,
                        second.places,
                        value,
                    ));
                    // Where the index tells the whole second symbol and the end
                    // of the block behind it
                    let Some(end) = end else { continue };
                    let Some(rest) = left.checked_sub(second.bits() + end.bits()) else {
                        continue;
                    };
                    for own in second.numbers() {
                        let number: i32 = (above + own) << end.bits() | i32::from(end.code);
                        let base: i32 = own + second.base() - number;
                        let index: usize =
                            ((own as usize) << end.bits() | usize::from(end.code)) << rest;
                        entries[index..][..1 << rest].fill(Entry::new(
                            head(bits + end.bits(), places + END),
                            base as u16,
                            second.places,
                            value,
                        ));
                    }
                }
            }
        }
    }
}

/// The entries for the blocks that one DC and one AC table code.
pub(crate) struct PairTables {
    /// [`ORDER`]. It stands beside the entries, so that a block needs one
    /// address for all of them.
    pub(super) order: [Place; 512],
    /// For the first [`DC_BITS`] bits of a block
    pub(super) dc: [Entry; 1 << DC_BITS],
    /// For [`AC_BITS`] bits anywhere behind its DC code
    pub(super) ac: [Entry; 1 << AC_BITS],
    /// For symbols that an index does not tell. An entry with [`CLOSER`] leads
    /// here: bits 0 to 7 of its `head` say how many more bits of the scan to
    /// take, and its `base`, where the entries for them begin.
    pub(super) long: [Entry; LONG_ENTRIES],
    /// Code and length of a block that repeats the DC value before it and has
    /// nothing else: DC size 0, end of the block. No bits if there is no such
    /// code.
    pub(super) repeat: (u32, u32),
}

impl PairTables {
    /// Nothing but zeros. With any other values in it, the program would hold
    /// all 21 KB of this constant.
    const ZEROS: Self = Self {
        order: [Place::P0; 512],
        dc: [Entry::new(0, 0, 0, 0); 1 << DC_BITS],
        ac: [Entry::new(0, 0, 0, 0); 1 << AC_BITS],
        long: [Entry::new(0, 0, 0, 0); LONG_ENTRIES],
        repeat: (0, 0),
    };

    /// Adds the tables for `dc` and `ac` to `all`, where they are made in place:
    /// they are too large for a small stack.
    ///
    /// `false` if there is no memory, and for tables that
    /// [`HuffmanTable::build`] accepts but no encoder makes: more codes of a
    /// length than there are, or too many long ones.
    pub(crate) fn add_to(all: &mut Vec<Self>, dc: &HuffmanTable, ac: &HuffmanTable) -> bool {
        if all.try_reserve_exact(1).is_err() {
            return false;
        }
        all.push(Self::ZEROS);
        let is_made: bool = all
            .last_mut()
            .is_some_and(|tables| tables.enter(dc, ac).is_some());
        if !is_made {
            all.pop();
        }
        is_made
    }

    fn enter(&mut self, dc: &HuffmanTable, ac: &HuffmanTable) -> Option<()> {
        self.order = ORDER;
        self.dc.fill(NONE);
        self.ac.fill(NONE);
        self.long.fill(LEAVE);
        let mut long = Long {
            entries: &mut self.long,
            used: 2, // for `NONE`
        };
        let firsts = Short::enter(dc, true, &mut self.dc, &mut long)?;
        let seconds = Short::enter(ac, false, &mut self.ac, &mut long)?;
        firsts.enter_pairs(&seconds, &mut self.dc);
        seconds.enter_pairs(&seconds, &mut self.ac);
        let zero = |table: &HuffmanTable| table.codes().find(|code| code.2 == 0);
        if let (Some(size), Some(end)) = (zero(dc), zero(ac)) {
            self.repeat = (size.0 << end.1 | end.0, u32::from(size.1 + end.1));
        }
        Some(())
    }

    /// The tables of the process, if `dc` and `ac` are the two of Annex K for
    /// luminance or the two for chrominance, which most files use. `None` also
    /// if they are not made yet and there is no memory for them.
    pub(crate) fn of_annex_k(dc: &HuffmanTable, ac: &HuffmanTable) -> Option<&'static Self> {
        static PAIRS: [OnceBox<[PairTables; 1]>; 2] = [OnceBox::new(), OnceBox::new()];
        // Before they are made, no table is one of them.
        let [dc_luma, dc_chroma, ac_luma, ac_chroma] = made_std_huffman_tables()?;
        let is =
            |pair: [&HuffmanTable; 2]| core::ptr::eq(dc, pair[0]) && core::ptr::eq(ac, pair[1]);
        let pair: &OnceBox<[PairTables; 1]> = if is([dc_luma, ac_luma]) {
            &PAIRS[0]
        } else if is([dc_chroma, ac_chroma]) {
            &PAIRS[1]
        } else {
            return None;
        };
        let [tables] = match pair.get() {
            Some(made) => made,
            None => {
                // A `Vec` can be refused memory, a `Box` cannot. One that is full
                // becomes a box without another allocation.
                let mut tables: Vec<Self> = Vec::new();
                if !Self::add_to(&mut tables, dc, ac) {
                    return None;
                }
                pair.publish(tables.into_boxed_slice().try_into().ok()?)
            }
        };
        Some(tables)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::huffman_table::std_huffman_tables;
    use crate::decode::random_scan_tests::{Code, Random};

    /// What some bits of a scan mean for a block.
    #[derive(Debug, PartialEq)]
    struct Reading {
        /// Of all symbols, and of the first one
        bits: [u32; 2],
        /// Places of all symbols, and of the last one of two
        places: [usize; 2],
        is_end: bool,
        /// Places from the first one of these symbols, and values, but for 0
        coefficients: Vec<(usize, i16)>,
    }

    /// What an entry says about `word`, as [`super::super::mcu_runs`] reads it.
    fn by_entry(entry: &Entry, word: u64) -> Option<Reading> {
        let head: u32 = entry.head();
        let places: u32 = head >> PLACES;
        if places >= CLOSER {
            return None;
        }
        let bits: u32 = head & 63;
        assert_eq!((head & 255, head >> 16 & 255), (bits, 0));
        let number: u64 = word >> (64 - bits);
        let last: i16 = (number as u16).wrapping_add(entry.base()) as i16;
        let is_end: bool = places >= END;
        let count: usize = (places & 63) as usize;
        if entry.gap() == 0 && entry.first() != 0 {
            // One coefficient and the end of the block: `first` is the same.
            assert_eq!((entry.first(), is_end), (last, true));
        }
        Some(Reading {
            bits: [bits, head >> 8 & 255],
            places: [count, entry.gap()],
            is_end,
            coefficients: [(entry.gap(), entry.first()), (0, last)]
                .into_iter()
                .skip(usize::from(entry.gap() == 0))
                .filter(|coefficient| coefficient.1 != 0)
                .map(|(behind, value)| (count - 1 - behind, value))
                .collect(),
        })
    }

    /// The same by the tables that take one symbol at a time, for as many
    /// symbols as an entry has room for by its rules.
    fn by_symbol(
        first: &Code,
        ac: &Code,
        is_dc: bool,
        index_bits: u32,
        word: u64,
    ) -> Option<Reading> {
        // Bits, places, bits that tell code and sign, value, and what it is
        let read = |code: &Code, is_dc: bool, at: u32| {
            let (symbol, length) = code.table.lookup((word << at >> 48) as u16).ok()?;
            let (run, size): (usize, u32) = if is_dc {
                (0, u32::from(symbol))
            } else {
                (usize::from(symbol >> 4), u32::from(symbol & 15))
            };
            let length: u32 = u32::from(length);
            if size > 15 {
                return None;
            }
            let value: i32 = if size == 0 {
                0
            } else {
                let magnitude: i32 = (word << at << length >> (64 - size)) as i32;
                if magnitude >> (size - 1) == 0 {
                    magnitude - (1 << size) + 1
                } else {
                    magnitude
                }
            };
            let is_end: bool = !is_dc && size == 0 && run != 15;
            let places: usize = if is_end { 1 } else { run + 1 };
            Some((
                length + size,
                places,
                length + u32::from(size > 0),
                value,
                is_end,
            ))
        };
        let (bits, places, prefix, value, is_end) = read(first, is_dc, 0)?;
        let mut reading = Reading {
            bits: [bits, bits],
            places: [places, 0],
            is_end,
            coefficients: Vec::new(),
        };
        if value != 0 {
            reading.coefficients.push((places - 1, value as i16));
        }
        let is_told: bool = prefix <= index_bits && bits <= MOST_BITS;
        if is_end || !is_told || bits >= index_bits || i8::try_from(value).is_err() {
            return Some(reading);
        }
        let left: u32 = index_bits - bits;
        let Some((more, further, prefix, value, is_end)) = read(ac, false, bits) else {
            return Some(reading);
        };
        if prefix > left || bits + more > MOST_BITS {
            return Some(reading);
        }
        reading.bits[0] += more;
        reading.is_end = is_end;
        if is_end {
            return Some(reading);
        }
        reading.places = [places + further, further];
        if value != 0 {
            reading
                .coefficients
                .push((places + further - 1, value as i16));
        }
        // The end of the block has the first code of those that stand for it.
        let end: Option<&(u8, u32, u32)> = ac
            .codes
            .iter()
            .find(|code| code.0 & 15 == 0 && code.0 != 0xF0);
        if let (Some(&(_, code, length)), Some(rest)) = (end, left.checked_sub(more)) {
            let is_next: bool = word << reading.bits[0] >> (64 - length) == u64::from(code);
            if length <= rest && is_next {
                reading.bits[0] += length;
                reading.is_end = true;
            }
        }
        Some(reading)
    }

    /// Safe code throughout, so Miri only needs a sample of the entries.
    const EVERY: usize = if cfg!(miri) { 97 } else { 1 };

    /// Compares the entries of all indices, for some bits behind them.
    fn compare(random: &mut Random, dc: &Code, ac: &Code, what: &str) -> [usize; 3] {
        let mut all: Vec<PairTables> = Vec::new();
        assert!(PairTables::add_to(&mut all, &dc.table, &ac.table), "{what}");
        let tables: &PairTables = &all[0];
        let mut symbols: [usize; 3] = [0; 3];
        let ways: [(&Code, bool, u32, &[Entry]); 2] = [
            (dc, true, DC_BITS, &tables.dc),
            (ac, false, AC_BITS, &tables.ac),
        ];
        for (first, is_dc, index_bits, entries) in ways {
            for (index, entry) in entries.iter().enumerate().step_by(EVERY) {
                let behind: [u64; 6] = [
                    0,
                    u64::MAX,
                    random.next(),
                    random.next(),
                    random.next(),
                    random.next(),
                ];
                for bits in behind {
                    let word: u64 = (index as u64) << (64 - index_bits) | bits >> index_bits;
                    let head: u32 = entry.head();
                    let entry: &Entry = if head >> PLACES >= CLOSER {
                        // Whatever is not an entry of its own leads to others.
                        assert_eq!(head >> 8, CLOSER << 16, "{what}");
                        let more: u64 = word << index_bits >> (64 - (head & 255));
                        &tables.long[usize::from(entry.base()) + more as usize]
                    } else {
                        entry
                    };
                    let found: Option<Reading> = by_entry(entry, word);
                    let expected: Option<Reading> = by_symbol(first, ac, is_dc, index_bits, word);
                    assert_eq!(found, expected, "{what}: is_dc {is_dc}, {word:064b}");
                    if let Some(found) = found {
                        let has_pair: bool = found.places[1] > 0;
                        symbols[usize::from(has_pair) + usize::from(has_pair && found.is_end)] += 1;
                    }
                }
            }
        }
        symbols
    }

    fn annex_k() -> [Code; 4] {
        use crate::common::tables::*;
        [
            Code::new(&DC_LUMINANCE_BITS, &DC_LUMINANCE_VALUES),
            Code::new(&DC_CHROMINANCE_BITS, &DC_CHROMINANCE_VALUES),
            Code::new(&AC_LUMINANCE_BITS, &AC_LUMINANCE_VALUES),
            Code::new(&AC_CHROMINANCE_BITS, &AC_CHROMINANCE_VALUES),
        ]
    }

    /// Every entry says what the decoder of single symbols finds in the same
    /// bits, and has the two symbols and the end of the block if they fit.
    #[test]
    fn entries_hold_the_symbols_of_their_index() {
        let mut random = Random(1);
        let [dc_luma, dc_chroma, ac_luma, ac_chroma] = annex_k();
        for (dc, ac) in [(&dc_luma, &ac_luma), (&dc_chroma, &ac_chroma)] {
            // The comparison would mean less if there were no pairs.
            let [_, pairs, pairs_and_end] = compare(&mut random, dc, ac, "Annex K");
            assert!(cfg!(miri) || (pairs > 2900 && pairs_and_end > 30));
        }
        let count: u64 = if cfg!(miri) { 1 } else { 300 };
        for seed in 0..count {
            let mut random = Random(seed);
            let is_wild: bool = random.one_in(2);
            let dc = Code::random(&mut random, true, is_wild);
            let ac = Code::random(&mut random, false, is_wild);
            compare(&mut random, &dc, &ac, &alloc::format!("tables {seed}"));
        }
    }

    /// Whatever [`HuffmanTable::build`] accepts is either refused or right.
    #[test]
    fn tables_of_any_segment_are_right_or_refused() {
        let mut random = Random(2);
        let count: usize = if cfg!(miri) { 3 } else { 4000 };
        let mut made: usize = 0;
        for i in 0..count {
            let mut code = |is_dc: bool| -> Option<Code> {
                let mut counts = [0u8; 17];
                let mut left: usize = [4, 20, 256][random.below(3)];
                let first: usize = 1 + random.below(16);
                for length in (first..17).chain(1..first) {
                    if random.one_in(2) {
                        let most: usize = if length < 8 { 1 << length } else { 256 };
                        let count: usize = random.below(left.min(most).min(255) + 1);
                        counts[length] = count as u8;
                        left -= count;
                    }
                }
                let total: usize = counts.iter().map(|&count| usize::from(count)).sum();
                let symbols: Vec<u8> = (0..total)
                    .map(|_| random.next() as u8 & if is_dc { 31 } else { 255 })
                    .collect();
                HuffmanTable::build(&counts, &symbols).ok()?;
                Some(Code::new(&counts, &symbols))
            };
            let (Some(dc), Some(ac)) = (code(true), code(false)) else {
                continue;
            };
            let is_malformed = |code: &Code| code.codes.iter().any(|code| code.1 >> code.2 != 0);
            let mut all: Vec<PairTables> = Vec::new();
            let is_made: bool = PairTables::add_to(&mut all, &dc.table, &ac.table);
            assert_eq!(all.len(), usize::from(is_made));
            if is_malformed(&dc) || is_malformed(&ac) {
                assert!(!is_made, "tables {i}");
            } else if is_made {
                made += 1;
                compare(&mut random, &dc, &ac, &alloc::format!("tables {i}"));
            }
        }
        assert!(made >= count / 20, "only {made} of {count}");
    }

    /// The two pairs of Annex K are recognized, and made once.
    #[test]
    fn tables_of_annex_k_are_made_once() {
        let [dc_luma, dc_chroma, ac_luma, ac_chroma] = std_huffman_tables();
        for (dc, ac) in [(dc_luma, ac_luma), (dc_chroma, ac_chroma)] {
            let tables: &PairTables = PairTables::of_annex_k(dc, ac).unwrap();
            assert!(core::ptr::eq(
                tables,
                PairTables::of_annex_k(dc, ac).unwrap()
            ));
            let mut own: Vec<PairTables> = Vec::new();
            assert!(PairTables::add_to(&mut own, dc, ac));
            assert!(tables.dc == own[0].dc && tables.ac == own[0].ac);
            assert!(tables.long == own[0].long);
        }
        assert!(PairTables::of_annex_k(dc_luma, ac_chroma).is_none());
        let copy: HuffmanTable = HuffmanTable::clone(dc_luma);
        assert!(PairTables::of_annex_k(&copy, ac_luma).is_none());
    }

    /// Place `left` holds the coefficient that `left + 1` others can follow.
    #[test]
    fn places_go_from_the_end_of_the_block() {
        for (left, &place) in ORDER.iter().enumerate() {
            let expected: usize = if left < 63 {
                ZIGZAG_ORDER[62 - left]
            } else {
                63
            };
            assert_eq!(place as usize, expected);
        }
        assert_eq!(ORDER[0] as usize, ZIGZAG_ORDER[62]);
    }
}

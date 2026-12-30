//! The AC scans of progressive Huffman files (ITU-T T.81, G.1.2.2 and G.1.2.3).
//!
//! Such a scan has a Huffman table of its own, made from how often each symbol
//! occurs in it, so the table is known only after the last block. libjpeg-turbo
//! (`jcphuff.c`) therefore walks over the coefficients twice and finds the same
//! codes both times. Here the first walk writes them down, and the second one
//! only looks each of them up in the table. The idea is from fastlibjpeg,
//! jpegli and Bun (`docs/PROVENANCE.md`). Only a scan with very many codes is
//! read twice, so that the list never takes more memory than the coefficients.

use crate::common::error::{JpegError, Result};
use crate::encode::huff_opt::gen_optimal_table;
use crate::encode::huffman_encode::{write_word, BitWriter, HuffTable};
use crate::encode::progressive::ProgressiveScan;
use crate::simd::{run_bit_work, BitWork};
use alloc::string::ToString;
use alloc::vec::Vec;

#[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))]
use crate::simd::aarch64::magnitudes::magnitudes;
#[cfg(all(target_arch = "x86_64", feature = "simd"))]
use crate::simd::x86_64::magnitudes::magnitudes;
#[cfg(not(all(
    any(target_arch = "aarch64", target_arch = "x86_64"),
    target_endian = "little",
    feature = "simd"
)))]
use scalar_magnitudes as magnitudes;

/// The symbol for sixteen zeros.
const SIXTEEN_ZEROS: u32 = 0xF0;
/// In place of a symbol, for bits that have none before them.
const NO_SYMBOL: u32 = 256;
/// The longest run of blocks that one symbol can end (G.1.2.2).
const LONGEST_RUN: u32 = 0x7FFF;
/// `jcphuff.c` ends a run of blocks early when another block could bring it
/// past this many correction bits. The standard does not ask for that.
const MAX_CORRECTION_BITS: u32 = 1000;
/// More than the codes of one block: 63 for its coefficients at most, 4 for the
/// 16-bit parts of its correction bits, 3 for sixteen zeros each, and its end.
const BLOCK_ROOM: usize = 128;
/// The list may hold this many codes for each block of the scan. They take as
/// many bytes as the block's coefficients. In the longest scan of each of the 24
/// Kodak photos a block has at most 17 on average at quality 95, and 29 at 98.
const CODES_PER_BLOCK: usize = 32;
/// The shortest list. It has room for a run of blocks with all its correction
/// bits, and for two blocks more.
const FEWEST_CODES: usize = 4096;

/// The coefficients of a block without their `al` low bits (the point transform
/// of G.1.2.1). Each word has one bit for each coefficient, and that of the
/// first one is the lowest.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Magnitudes {
    pub(crate) nonzero: u64,
    /// The magnitude is 1.
    pub(crate) one: u64,
    /// The lowest bit that is left.
    pub(crate) odd: u64,
    pub(crate) negative: u64,
}

/// What the kernels of `simd` compute eight coefficients at a time.
#[cfg_attr(
    all(
        any(target_arch = "aarch64", target_arch = "x86_64"),
        target_endian = "little",
        feature = "simd"
    ),
    cfg(test)
)]
#[inline(always)]
pub(crate) fn scalar_magnitudes(block: &[i16; 64], al: u8) -> Magnitudes {
    let mut all: Magnitudes = Magnitudes::default();
    for (at, &coefficient) in block.iter().enumerate() {
        let magnitude: u16 = coefficient.unsigned_abs() >> al;
        all.nonzero |= u64::from(magnitude != 0) << at;
        all.one |= u64::from(magnitude == 1) << at;
        all.odd |= u64::from(magnitude & 1) << at;
        all.negative |= u64::from(coefficient < 0) << at;
    }
    all
}

/// An AC scan and the coefficients of its component. It has the first `columns`
/// blocks of each of the first `rows` rows, which lie `stride` blocks apart.
pub(crate) struct AcBlocks<'a> {
    pub(crate) scan: &'a ProgressiveScan,
    pub(crate) restart_interval: u16,
    pub(crate) blocks: &'a [[i16; 64]],
    pub(crate) stride: usize,
    pub(crate) columns: usize,
    pub(crate) rows: usize,
}

/// The codes of one AC scan, in the order of the file.
pub(crate) struct AcScan {
    /// `symbol << 21 | count << 16 | bits`: a symbol and the `count` bits behind
    /// its code. Those from `used` on are only room.
    codes: Vec<u32>,
    used: usize,
    /// These are all codes of the scan. When it has too many for the list, only
    /// its last ones are here.
    is_whole: bool,
    /// Where in `codes` a restart interval begins.
    restarts: Vec<usize>,
    /// How often each symbol occurs. `gen_optimal_table` wants one entry more.
    counts: [u32; 257],
    /// How many blocks in a row have ended and wait for their common symbol,
    /// where in `codes` its place is, and how many correction bits these blocks
    /// have behind it.
    run: u32,
    run_at: usize,
    run_corrections: u32,
}

impl AcScan {
    pub(crate) fn new() -> Self {
        Self {
            codes: Vec::new(),
            used: 0,
            is_whole: true,
            restarts: Vec::new(),
            counts: [0; 257],
            run: 0,
            run_at: 0,
            run_corrections: 0,
        }
    }

    /// Finds the codes of a scan, in place of those it held before.
    pub(crate) fn read(&mut self, source: &AcBlocks<'_>) -> Result<()> {
        self.walk(source, None)
    }

    fn walk<'b>(&mut self, source: &AcBlocks<'b>, output: Option<&mut Output<'b>>) -> Result<()> {
        self.used = 0;
        self.is_whole = true;
        self.restarts.clear();
        self.counts = [0; 257];
        self.run = 0;
        match source.scan.ah {
            0 => run_bit_work(Reading::<false>(self, source, output)),
            _ => run_bit_work(Reading::<true>(self, source, output)),
        }
    }

    /// The Huffman table that makes this scan the shortest, as `cjpeg` makes it.
    pub(crate) fn optimal_table(&self) -> ([u8; 17], Vec<u8>) {
        gen_optimal_table(&self.counts)
    }

    /// Writes the scan that [`Self::read`] has read from `source`, up to its last
    /// bit. `table` must have all its symbols. The codes that did not stay in the
    /// list are found again.
    pub(crate) fn write(
        &mut self,
        source: &AcBlocks<'_>,
        table: &HuffTable,
        writer: &mut BitWriter,
    ) -> Result<()> {
        let mut output: Output = Output {
            entries: [0; 512],
            writer,
            markers: 0,
        };
        let codes = table.ehufco.iter().zip(&table.ehufsi);
        for (entry, (&code, &length)) in output.entries.iter_mut().zip(codes) {
            *entry = u32::from(code) << 8 | u32::from(length);
        }
        if !self.is_whole {
            self.walk(source, Some(&mut output))?;
        }
        self.hand_over(Some(&mut output));
        Ok(())
    }

    /// Makes room for the codes of two blocks. A list that has `most` codes, or
    /// gets no more memory, does not grow. Its codes go to `output` then, or are
    /// forgotten when that is not there yet.
    #[cold]
    #[inline(never)]
    fn make_room(&mut self, most: usize, output: Option<&mut Output<'_>>) -> Result<()> {
        let needed: usize = (self.used + 2 * BLOCK_ROOM).max(FEWEST_CODES);
        if needed <= most {
            // `most`, or a half of it, a quarter and so on.
            let longer: usize = most >> (most / needed).ilog2();
            let more: usize = longer - self.codes.len();
            if self.codes.try_reserve_exact(more).is_ok() {
                self.codes.resize(longer, 0);
                return Ok(());
            }
            if self.codes.is_empty() {
                return Err(JpegError::AllocationFailed {
                    what: "codes of a progressive scan",
                    bytes: 4 * longer as u64,
                });
            }
        }
        self.hand_over(output);
        Ok(())
    }

    /// Gives the codes to `output` and removes them. Those of a run that has not
    /// ended yet stay.
    fn hand_over(&mut self, output: Option<&mut Output<'_>>) {
        let end: usize = if self.run > 0 { self.run_at } else { self.used };
        if let Some(output) = output {
            run_bit_work(Writing(&self.codes[..end], &self.restarts, output));
        }
        self.is_whole = false;
        self.restarts.clear();
        self.codes.copy_within(end..self.used, 0);
        self.used -= end;
        self.run_at = 0;
    }

    /// The first scan of a band: how large each coefficient is, and its bits.
    #[inline(always)]
    fn first(&mut self, block: &[i16; 64], band: Band) -> Result<()> {
        let mut left: u64 = magnitudes(block, band.al).nonzero & band.mask();
        if left == 0 {
            self.end_block(0, 0);
            return Ok(());
        }
        self.end_run();
        let mut codes: Codes = self.codes_of_block();
        let mut next: u32 = band.first;
        while left != 0 {
            let at: u32 = left.trailing_zeros();
            left &= left - 1;
            let mut zeros: u32 = at - next;
            next = at + 1;
            while zeros > 15 {
                codes.push(SIXTEEN_ZEROS, 0, 0);
                zeros -= 16;
            }
            let coefficient: i32 = block[at as usize & 63].into();
            let magnitude: u32 = coefficient.unsigned_abs() >> band.al;
            let count: u32 = u32::BITS - magnitude.leading_zeros();
            // No symbol says 16 bits. Only a caller's own coefficients can have
            // so many, and `jpegtran` refuses them too (`JERR_BAD_DCT_COEF`,
            // P4-35).
            if count > 15 {
                return Err(JpegError::CorruptData(
                    "DCT coefficient out of range for Huffman coding".to_string(),
                ));
            }
            // A negative coefficient has the complement of its magnitude.
            let bits: u32 = (magnitude ^ (coefficient >> 31) as u32) & ((1 << count) - 1);
            codes.push(zeros << 4 | count, bits, count);
        }
        self.used += codes.len;
        if next <= band.last {
            self.end_block(0, 0);
        }
        Ok(())
    }

    /// A later scan of a band: the sign of each coefficient that was 0 so far,
    /// and one more bit of each other one.
    #[inline(always)]
    fn refine(&mut self, block: &[i16; 64], band: Band) {
        let all: Magnitudes = magnitudes(block, band.al);
        let old: u64 = all.nonzero & !all.one & band.mask();
        let mut new: u64 = all.one & band.mask();
        if old | new == 0 {
            self.end_block(0, 0);
            return;
        }
        if new != 0 {
            // They have symbols of their own.
            self.end_run();
        }
        let corrections: Corrections = Corrections::new(old, all.odd);
        let mut codes: Codes = self.codes_of_block();
        // Behind the last symbol: the first coefficient, and how many of the
        // correction bits are written.
        let (mut next, mut written): (u32, u32) = (band.first, 0);
        while new != 0 {
            let at: u32 = new.trailing_zeros();
            new &= new - 1;
            let before: u32 = corrections.before(at);
            let mut zeros: u32 = at - next - (before - written);
            if zeros > 15 {
                (zeros, written) = codes.push_sixteen_zeros(&corrections, next, written, at);
            }
            let is_positive: u32 = (all.negative >> at & 1 ^ 1) as u32;
            let (bits, count): (u64, u32) = corrections.between(written, before);
            codes.push_with_corrections(zeros << 4 | 1, is_positive, 1, bits, count);
            (next, written) = (at + 1, before);
        }
        self.used += codes.len;
        if next <= band.last {
            let (bits, count): (u64, u32) = corrections.between(written, corrections.count);
            self.end_block(bits, count);
        }
    }

    /// The rest of a block is 0 but for `count` correction bits.
    #[inline(always)]
    fn end_block(&mut self, corrections: u64, count: u32) {
        let is_first: bool = self.run == 0;
        if is_first {
            self.run_at = self.used;
            self.run_corrections = 0;
        }
        let mut codes: Codes = self.codes_of_block();
        if is_first {
            // `end_run` fills this place.
            codes.push_bits(0, 0);
        }
        codes.push_corrections(corrections, count);
        self.used += codes.len;
        self.run += 1;
        self.run_corrections += count;
        if self.run == LONGEST_RUN || self.run_corrections > MAX_CORRECTION_BITS - 63 {
            self.end_run();
        }
    }

    /// Writes the symbol of the blocks that have ended since the last one.
    #[inline(always)]
    fn end_run(&mut self) {
        if self.run > 0 {
            let count: u32 = self.run.ilog2();
            let symbol: u32 = count << 4;
            self.counts[symbol as usize] += 1;
            self.codes[self.run_at] = symbol << 21 | count << 16 | (self.run - (1 << count));
            self.run = 0;
        }
    }

    /// The room behind the codes that are there. `used` grows by the length of
    /// what this gives.
    #[inline(always)]
    fn codes_of_block(&mut self) -> Codes<'_> {
        Codes {
            room: self.codes[self.used..]
                .first_chunk_mut()
                .expect("`Reading` makes room for two blocks before each block"),
            len: 0,
            counts: &mut self.counts,
        }
    }
}

/// The coefficients of a scan in zigzag order, and how many low bits of each it
/// leaves out.
#[derive(Clone, Copy)]
struct Band {
    first: u32,
    last: u32,
    al: u8,
}

impl Band {
    /// One bit for each of its coefficients.
    #[inline(always)]
    fn mask(self) -> u64 {
        u64::MAX >> (63 - self.last) & u64::MAX << self.first
    }
}

/// The correction bits of a block.
struct Corrections {
    /// The coefficients they belong to.
    of: u64,
    count: u32,
    /// The bits themselves. That of the last coefficient is the lowest.
    bits: u64,
}

impl Corrections {
    #[inline(always)]
    fn new(of: u64, odd: u64) -> Self {
        let count: u32 = of.count_ones();
        let mut bits: u64 = 0;
        let mut left: u64 = of;
        let mut read: u32 = 0;
        // Four at a time, because the processor guesses the end of a loop of
        // few rounds better. Bits too many are at the low end.
        while read < count {
            for _ in 0..4 {
                bits = bits << 1 | odd.wrapping_shr(left.trailing_zeros()) & 1;
                left &= left.wrapping_sub(1);
            }
            read += 4;
        }
        Self {
            of,
            count,
            bits: bits >> (read - count),
        }
    }

    /// How many belong to coefficients before `at`.
    #[inline(always)]
    fn before(&self, at: u32) -> u32 {
        (self.of & ((1 << at) - 1)).count_ones()
    }

    /// Those from number `from` to number `to`, and how many they are.
    #[inline(always)]
    fn between(&self, from: u32, to: u32) -> (u64, u32) {
        let count: u32 = to - from;
        (self.bits >> (self.count - to) & ((1 << count) - 1), count)
    }
}

/// Adds the codes of one block.
struct Codes<'a> {
    room: &'a mut [u32; BLOCK_ROOM],
    len: usize,
    counts: &'a mut [u32; 257],
}

impl Codes<'_> {
    /// Adds a symbol and at most 16 bits behind it.
    #[inline(always)]
    fn push(&mut self, symbol: u32, bits: u32, count: u32) {
        self.counts[symbol as usize & 0xFF] += 1;
        self.push_code(symbol, bits, count);
    }

    /// Adds at most 16 bits that have no symbol.
    #[inline(always)]
    fn push_bits(&mut self, bits: u32, count: u32) {
        self.push_code(NO_SYMBOL, bits, count);
    }

    #[inline(always)]
    fn push_code(&mut self, symbol: u32, bits: u32, count: u32) {
        debug_assert!(self.len < BLOCK_ROOM && count <= 16 && bits >> count == 0);
        self.room[self.len % BLOCK_ROOM] = symbol << 21 | count << 16 | bits;
        self.len += 1;
    }

    #[inline(always)]
    fn push_corrections(&mut self, corrections: u64, count: u32) {
        let mut left: u32 = count;
        while left > 0 {
            let count: u32 = left.min(16);
            left -= count;
            self.push_bits((corrections >> left) as u32 & ((1 << count) - 1), count);
        }
    }

    /// Adds the symbols for sixteen zeros in front of the new coefficient `at`.
    /// `next` and `written` are as in [`AcScan::refine`]. Gives how many zeros
    /// are left in front of `at`, and how many correction bits are written.
    #[cold]
    #[inline(never)]
    fn push_sixteen_zeros(
        &mut self,
        corrections: &Corrections,
        next: u32,
        mut written: u32,
        at: u32,
    ) -> (u32, u32) {
        let (mut next, mut zeros): (u32, u32) = (next, 0);
        // Such a symbol comes as late as at the next coefficient that is not 0.
        let mut left: u64 = (corrections.of | 1 << at) & u64::MAX << next;
        while next <= at {
            let coefficient: u32 = left.trailing_zeros();
            left &= left - 1;
            zeros += coefficient - next;
            next = coefficient + 1;
            while zeros > 15 {
                let before: u32 = corrections.before(coefficient);
                let (bits, count): (u64, u32) = corrections.between(written, before);
                self.push_with_corrections(SIXTEEN_ZEROS, 0, 0, bits, count);
                written = before;
                zeros -= 16;
            }
        }
        (zeros, written)
    }

    /// Adds a symbol, its own bit if it has one, and the correction bits that
    /// wait for it.
    #[inline(always)]
    fn push_with_corrections(
        &mut self,
        symbol: u32,
        bit: u32,
        own: u32,
        corrections: u64,
        count: u32,
    ) {
        if own + count <= 16 {
            self.push(symbol, bit << count | corrections as u32, own + count);
        } else {
            self.push(symbol, bit, own);
            self.push_corrections(corrections, count);
        }
    }
}

/// Reads the blocks of a scan. `IS_LATER` tells the two kinds of scans apart.
struct Reading<'a, 'b, const IS_LATER: bool>(
    &'a mut AcScan,
    &'a AcBlocks<'b>,
    Option<&'a mut Output<'b>>,
);

impl<const IS_LATER: bool> BitWork for Reading<'_, '_, IS_LATER> {
    type Output = Result<()>;

    #[inline(always)]
    fn run(self) -> Result<()> {
        let Self(codes, source, mut output) = self;
        let AcBlocks { scan, columns, .. } = *source;
        let band: Band = Band {
            first: scan.ss.into(),
            last: scan.se.into(),
            al: scan.al,
        };
        let interval: usize = match source.restart_interval {
            0 => usize::MAX,
            interval => interval.into(),
        };
        let most: usize = (CODES_PER_BLOCK * columns * source.rows).max(FEWEST_CODES);
        let mut left: usize = interval;
        // A picture without columns may have fewer blocks than its rows say.
        let rows: usize = if columns == 0 { 0 } else { source.rows };
        for row in 0..rows {
            for block in &source.blocks[row * source.stride..][..columns] {
                if codes.codes.len() - codes.used < 2 * BLOCK_ROOM {
                    codes.make_room(most, output.as_deref_mut())?;
                }
                if left == 0 {
                    codes.end_run();
                    codes.restarts.push(codes.used);
                    left = interval;
                }
                left -= 1;
                if IS_LATER {
                    codes.refine(block, band);
                } else {
                    codes.first(block, band)?;
                }
            }
        }
        codes.end_run();
        Ok(())
    }
}

/// Where the codes of a scan go.
struct Output<'a> {
    /// `code << 8 | length` for each symbol, and 0 for `NO_SYMBOL`.
    entries: [u32; 512],
    writer: &'a mut BitWriter,
    /// How many restart markers are written.
    markers: u8,
}

/// Writes codes and the restart markers between them.
struct Writing<'a, 'b>(&'a [u32], &'a [usize], &'a mut Output<'b>);

impl BitWork for Writing<'_, '_> {
    type Output = ();

    #[inline(always)]
    fn run(self) {
        let Self(codes, restarts, output) = self;
        let mut from: usize = 0;
        for &to in restarts {
            write_codes(&codes[from..to], &output.entries, output.writer);
            output.writer.flush_restart();
            output.writer.write_restart_marker(output.markers % 8);
            output.markers = output.markers.wrapping_add(1);
            from = to;
        }
        write_codes(&codes[from..], &output.entries, output.writer);
    }
}

#[inline(always)]
fn write_codes(codes: &[u32], entries: &[u32; 512], writer: &mut BitWriter) {
    const TOGETHER: usize = 64;
    for codes in codes.chunks(TOGETHER) {
        // SAFETY: a code and its bits have at most 32 bits. With those that wait
        // in the writer, `TOGETHER` of them fill at most `TOGETHER / 2 + 1`
        // words of 64 bits. Each word takes 16 bytes of room, because every byte
        // of 0xFF gets a zero behind it. The state goes back to the same writer
        // before anything else uses that.
        unsafe {
            let (mut bits, mut free, mut end) = writer.begin_block(16 * (TOGETHER / 2 + 1));
            for &code in codes {
                let entry: u32 = entries[(code >> 21) as usize & 511];
                let count: u32 = code >> 16 & 31;
                let value: u64 = u64::from(entry >> 8 << count | code & 0xFFFF);
                let length: u32 = (entry & 0xFF) + count;
                free -= length as i32;
                if free < 0 {
                    let rest: u32 = free.unsigned_abs();
                    end = write_word(bits << (length - rest) | value >> rest, end);
                    // Whatever is above the `rest` bits is shifted out later.
                    bits = value;
                    free += 64;
                } else {
                    bits = bits << length | value;
                }
            }
            writer.end_block(bits, free, end);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::huffman_encode::build_huff_table;
    use alloc::vec;

    /// Pseudo-random numbers (xorshift64*).
    struct Random(u64);

    impl Random {
        fn below(&mut self, limit: u32) -> u32 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32 % limit
        }

        /// A block in which `percent` of the coefficients are not 0, most of
        /// them small.
        fn block(&mut self, percent: u32) -> [i16; 64] {
            core::array::from_fn(|_| {
                if self.below(100) >= percent {
                    return 0;
                }
                let bits: u32 = 1 + self.below(4) * self.below(4);
                let magnitude: i16 = 1 + self.below(1 << bits) as i16;
                if self.below(2) == 0 {
                    magnitude
                } else {
                    -magnitude
                }
            })
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    enum Item {
        Symbol(u32),
        Bit(bool),
        Restart,
    }

    /// The scan as the flow charts of T.81 describe it (figures G.3 to G.9): one
    /// coefficient, symbol and bit at a time.
    #[derive(Default)]
    struct ByTheStandard {
        items: Vec<Item>,
        run: u32,
        corrections: Vec<bool>,
    }

    impl ByTheStandard {
        fn scan(scan: &ProgressiveScan, interval: usize, blocks: &[[i16; 64]]) -> Vec<Item> {
            let mut this: Self = Self::default();
            for (number, block) in blocks.iter().enumerate() {
                if interval > 0 && number > 0 && number % interval == 0 {
                    this.end_run();
                    this.items.push(Item::Restart);
                }
                this.block(scan, block);
            }
            this.end_run();
            this.items
        }

        fn block(&mut self, scan: &ProgressiveScan, block: &[i16; 64]) {
            let band = usize::from(scan.ss)..=usize::from(scan.se);
            let magnitude = |at: usize| i32::from(block[at]).unsigned_abs() >> scan.al;
            let has_symbol = |at: usize| match scan.ah {
                0 => magnitude(at) > 0,
                _ => magnitude(at) == 1,
            };
            let last: usize = band.clone().rev().find(|&at| has_symbol(at)).unwrap_or(0);
            let mut zeros: u32 = 0;
            let mut corrections: Vec<bool> = Vec::new();
            for at in band {
                if magnitude(at) == 0 {
                    zeros += 1;
                    continue;
                }
                while zeros > 15 && at <= last {
                    self.symbol(0xF0, &[]);
                    self.items.extend(corrections.drain(..).map(Item::Bit));
                    zeros -= 16;
                }
                if !has_symbol(at) {
                    corrections.push(magnitude(at) & 1 == 1);
                    continue;
                }
                let bits: Vec<bool> = if scan.ah == 0 {
                    let size: u32 = u32::BITS - magnitude(at).leading_zeros();
                    (0..size)
                        .rev()
                        .map(|bit| (magnitude(at) >> bit & 1 == 1) != (block[at] < 0))
                        .collect()
                } else {
                    vec![block[at] > 0]
                };
                self.symbol(zeros << 4 | bits.len() as u32, &bits);
                self.items.extend(corrections.drain(..).map(Item::Bit));
                zeros = 0;
            }
            if zeros > 0 || !corrections.is_empty() {
                self.run += 1;
                self.corrections.append(&mut corrections);
                // The second condition is `jcphuff.c`'s.
                if self.run == 0x7FFF || self.corrections.len() > 1000 - 64 + 1 {
                    self.end_run();
                }
            }
        }

        fn symbol(&mut self, symbol: u32, bits: &[bool]) {
            self.end_run();
            self.items.push(Item::Symbol(symbol));
            self.items.extend(bits.iter().copied().map(Item::Bit));
        }

        fn end_run(&mut self) {
            if self.run > 0 {
                let size: u32 = 31 - self.run.leading_zeros();
                self.items.push(Item::Symbol(size << 4));
                for bit in (0..size).rev() {
                    self.items.push(Item::Bit(self.run >> bit & 1 == 1));
                }
                self.items.extend(self.corrections.drain(..).map(Item::Bit));
                self.run = 0;
            }
        }
    }

    /// The bytes of a scan, which `flush` has filled up.
    fn bytes(items: &[Item], table: &HuffTable) -> Vec<u8> {
        fn fill_up(bits: &mut Vec<bool>, bytes: &mut Vec<u8>) {
            while !bits.len().is_multiple_of(8) {
                bits.push(true);
            }
            for byte in bits.chunks_exact(8) {
                let byte: u8 = byte.iter().fold(0, |byte, &bit| byte << 1 | u8::from(bit));
                bytes.push(byte);
                if byte == 0xFF {
                    bytes.push(0);
                }
            }
            bits.clear();
        }
        let (mut bits, mut bytes): (Vec<bool>, Vec<u8>) = (Vec::new(), Vec::new());
        let mut restarts: u8 = 0;
        for item in items {
            match *item {
                Item::Bit(bit) => bits.push(bit),
                Item::Symbol(symbol) => {
                    let length: u8 = table.ehufsi[symbol as usize];
                    assert!(length > 0, "the table has no code for {symbol:#x}");
                    let code: u16 = table.ehufco[symbol as usize];
                    bits.extend((0..length).rev().map(|bit| code >> bit & 1 == 1));
                }
                Item::Restart => {
                    fill_up(&mut bits, &mut bytes);
                    bytes.extend([0xFF, 0xD0 + restarts % 8]);
                    restarts = restarts.wrapping_add(1);
                }
            }
        }
        fill_up(&mut bits, &mut bytes);
        bytes
    }

    /// All of them, but only the first `few` under Miri, which needs about 25 ms
    /// for a block.
    fn some<T>(all: &[T], few: usize) -> &[T] {
        &all[..if cfg!(miri) { few } else { all.len() }]
    }

    fn scan(ss: u8, se: u8, ah: u8, al: u8) -> ProgressiveScan {
        ProgressiveScan {
            component_indices: vec![0],
            ss,
            se,
            ah,
            al,
        }
    }

    fn one_row<'a>(
        scan: &'a ProgressiveScan,
        restart_interval: u16,
        blocks: &'a [[i16; 64]],
    ) -> AcBlocks<'a> {
        AcBlocks {
            scan,
            restart_interval,
            blocks,
            stride: blocks.len(),
            columns: blocks.len(),
            rows: 1,
        }
    }

    /// Checks the counts and the bytes of a scan against the reference.
    #[track_caller]
    fn check(codes: &mut AcScan, scan: &ProgressiveScan, interval: u16, blocks: &[[i16; 64]]) {
        let source: AcBlocks = one_row(scan, interval, blocks);
        codes.read(&source).unwrap();
        let items: Vec<Item> = ByTheStandard::scan(scan, interval.into(), blocks);
        let mut counts: [u32; 257] = [0; 257];
        for item in &items {
            if let Item::Symbol(symbol) = item {
                counts[*symbol as usize] += 1;
            }
        }
        assert_eq!(codes.counts, counts, "{scan:?}, interval {interval}");
        let (lengths, values) = codes.optimal_table();
        let table: HuffTable = build_huff_table(&lengths, &values);
        let mut writer: BitWriter = BitWriter::new(0);
        codes.write(&source, &table, &mut writer).unwrap();
        writer.flush();
        assert!(
            writer.data() == bytes(&items, &table),
            "{scan:?}, interval {interval}: the bytes differ"
        );
    }

    #[test]
    fn scans_are_those_of_the_standard() {
        let mut random: Random = Random(0x1_2345);
        let mut codes: AcScan = AcScan::new();
        let count: usize = if cfg!(miri) { 40 } else { 400 };
        let bands: [(u8, u8); 6] = [(1, 63), (17, 40), (1, 5), (6, 63), (1, 1), (63, 63)];
        let bits: [(u8, u8); 6] = [(0, 0), (1, 0), (0, 2), (2, 1), (0, 13), (13, 12)];
        for &percent in some(&[15, 100, 0, 1, 4, 50], 2) {
            let blocks: Vec<[i16; 64]> = (0..count).map(|_| random.block(percent)).collect();
            for &(first, last) in some(&bands, 2) {
                for &(ah, al) in some(&bits, 2) {
                    for &interval in some(&[7, 0, 1], 1) {
                        let scan: ProgressiveScan = scan(first, last, ah, al);
                        check(&mut codes, &scan, interval, &blocks);
                    }
                }
            }
        }
    }

    /// The list holds 4,096 codes here. It is full when a run of blocks waits for
    /// its symbol, and for its last codes no longer.
    #[test]
    fn a_scan_with_too_many_codes_is_read_twice() {
        let mut random: Random = Random(5);
        let mut sign = || if random.below(2) == 0 { 1 } else { -1 };
        // 63 symbols a block, and in the middle 17 correction bits without one.
        let mut blocks: Vec<[i16; 64]> =
            (0..128).map(|_| core::array::from_fn(|_| sign())).collect();
        blocks[60..100].fill(core::array::from_fn(|at| match at {
            1..=17 => 2 + (at * at % 3 % 2) as i16,
            _ => 0,
        }));
        let codes_before_run: usize = 60 * 63;
        let full: usize = FEWEST_CODES - 2 * BLOCK_ROOM;
        assert!((codes_before_run + 2..codes_before_run + 2 * 40).contains(&full));
        for &(ah, al) in some(&[(1, 0), (0, 0), (0, 1)], 1) {
            for &interval in some(&[0, 50, 1], 1) {
                let mut codes: AcScan = AcScan::new();
                let scan: ProgressiveScan = scan(1, 63, ah, al);
                check(&mut codes, &scan, interval, &blocks);
                assert_eq!(codes.codes.len(), FEWEST_CODES);
                codes.read(&one_row(&scan, interval, &blocks)).unwrap();
                assert_eq!(codes.is_whole, al == 1);
            }
        }
    }

    /// A block with 62 symbols and an end meets the full list at each place.
    #[test]
    #[cfg_attr(miri, ignore = "no unsafe code that the other tests do not run")]
    fn a_long_block_has_room_wherever_it_begins() {
        let block = |codes: usize| core::array::from_fn(|at| (1..=codes).contains(&at).into());
        for first in 0..=63 {
            let mut blocks: Vec<[i16; 64]> = vec![block(62); 70];
            blocks[0] = block(first);
            for ah in [0, 1] {
                check(&mut AcScan::new(), &scan(1, 63, ah, 0), 0, &blocks);
            }
        }
    }

    /// The list never takes more memory than the coefficients.
    #[test]
    #[cfg_attr(miri, ignore = "no unsafe code that the other tests do not run")]
    fn the_list_of_codes_is_bounded() {
        for count in [129, 255, 256, 1_000, 5_000] {
            let blocks: Vec<[i16; 64]> = vec![[1; 64]; count];
            let mut codes: AcScan = AcScan::new();
            check(&mut codes, &scan(1, 63, 0, 0), 0, &blocks);
            assert_eq!(codes.codes.capacity(), 32 * count);
            // A shorter scan does not take the list for its own limit.
            check(&mut codes, &scan(1, 63, 1, 0), 9, &blocks[..129]);
            assert_eq!(codes.codes.capacity(), 32 * count);
        }
    }

    /// One symbol ends at most 32,767 blocks.
    #[test]
    #[cfg_attr(
        miri,
        ignore = "170,000 blocks, and no unsafe code that the other tests do not run"
    )]
    fn long_runs_of_empty_blocks_are_cut() {
        let mut blocks: Vec<[i16; 64]> = vec![[0; 64]; 170_000];
        let mut at: usize = 100;
        blocks[at][63] = 9;
        for run in [32_766, 32_767, 32_768] {
            at += run + 1;
            blocks[at][63] = -5;
        }
        // More than two whole runs are left.
        let mut codes: AcScan = AcScan::new();
        check(&mut codes, &scan(1, 63, 0, 0), 0, &blocks);
        check(&mut codes, &scan(1, 63, 3, 2), 0, &blocks);
        check(&mut codes, &scan(1, 63, 0, 0), 40_000, &blocks);
        check(&mut codes, &scan(1, 5, 0, 1), 0, &blocks[101..101 + 70_000]);
    }

    /// `jcphuff.c` ends a run early when it holds many correction bits.
    #[test]
    fn runs_end_before_their_corrections_are_too_many() {
        let mut codes: AcScan = AcScan::new();
        for &corrections in some(&[63, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 62], 1) {
            // Coefficients of 2 and 3 have one more bit in the last scan.
            let block: [i16; 64] = core::array::from_fn(|at| match at {
                0 => 0,
                at if at > corrections => 0,
                at => (2 + (at * at / 3 % 2) as i16) * if at % 3 == 0 { -1 } else { 1 },
            });
            let mut blocks: Vec<[i16; 64]> = vec![block; 1_000 / corrections + 40];
            check(&mut codes, &scan(1, 63, 1, 0), 0, &blocks);
            // A new coefficient behind all the others.
            blocks[20][63] = 1;
            check(&mut codes, &scan(1, 63, 1, 0), 0, &blocks);
        }
    }

    /// `jcphuff.c` and this module refuse a size of 16 bits.
    #[test]
    fn coefficients_of_16_bits_are_refused() {
        let mut codes: AcScan = AcScan::new();
        let mut block: [i16; 64] = [0; 64];
        block[7] = i16::MIN;
        let refused = codes.read(&one_row(&scan(1, 63, 0, 0), 0, &[block]));
        assert!(matches!(refused, Err(JpegError::CorruptData(_))));
        // What a refused scan left behind is not in the next one.
        check(&mut codes, &scan(1, 63, 0, 1), 0, &[block]);
        block[7] = -i16::MAX;
        check(&mut codes, &scan(1, 63, 0, 0), 0, &[block]);
    }

    #[test]
    fn a_scan_leaves_out_what_is_behind_its_columns_and_rows() {
        let mut random: Random = Random(77);
        let blocks: Vec<[i16; 64]> = (0..60).map(|_| random.block(20)).collect();
        let part: Vec<[i16; 64]> = [&blocks[..7], &blocks[10..17], &blocks[20..27]].concat();
        let scan: ProgressiveScan = scan(1, 63, 0, 0);
        let mut codes: AcScan = AcScan::new();
        let source: AcBlocks = AcBlocks {
            stride: 10,
            columns: 7,
            rows: 3,
            ..one_row(&scan, 5, &blocks)
        };
        codes.read(&source).unwrap();
        let mut whole: AcScan = AcScan::new();
        whole.read(&one_row(&scan, 5, &part)).unwrap();
        assert_eq!(codes.codes[..codes.used], whole.codes[..whole.used]);
        assert_eq!(codes.restarts, whole.restarts);
    }

    #[test]
    #[cfg(all(
        any(target_arch = "aarch64", target_arch = "x86_64"),
        target_endian = "little",
        feature = "simd"
    ))]
    fn the_kernel_computes_what_the_scalar_form_does() {
        let mut random: Random = Random(99);
        let mut values: Vec<i16> = vec![0, i16::MAX, i16::MIN, 300, -300];
        for bit in 0..15 {
            let power: i16 = 1 << bit;
            values.extend([power - 1, power, power + (bit > 0) as i16]);
            values.extend([1 - power, -power, -power - (bit > 0) as i16]);
        }
        for al in 0..=13 {
            // Each value at each place.
            for shift in 0..values.len() {
                let block: [i16; 64] =
                    core::array::from_fn(|at| values[(at + shift) % values.len()]);
                assert_eq!(magnitudes(&block, al), scalar_magnitudes(&block, al));
            }
            for _ in 0..50 {
                let block: [i16; 64] = random.block(30);
                assert_eq!(magnitudes(&block, al), scalar_magnitudes(&block, al));
            }
        }
    }
}

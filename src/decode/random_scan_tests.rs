//! Random Huffman tables and random entropy-coded segments for the tests of
//! [`super::pair_tables`], [`super::mcu_runs`], `pipeline_impl/run_rows.rs` and
//! `common/huffman_table.rs`.

use crate::common::huffman_table::HuffmanTable;
use alloc::vec;
use alloc::vec::Vec;

/// SplitMix64
pub(crate) struct Random(pub(crate) u64);

impl Random {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z: u64 = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Below `end`, which is not 0
    pub(crate) fn below(&mut self, end: usize) -> usize {
        (((self.next() >> 32) * end as u64) >> 32) as usize
    }

    pub(crate) fn one_in(&mut self, n: usize) -> bool {
        self.below(n) == 0
    }
}

/// A Huffman table and the codes that it was built from.
pub(crate) struct Code {
    pub(crate) table: HuffmanTable,
    /// Symbol, code, length
    pub(crate) codes: Vec<(u8, u32, u32)>,
}

impl Code {
    pub(crate) fn new(counts: &[u8; 17], symbols: &[u8]) -> Self {
        let mut codes: Vec<(u8, u32, u32)> = Vec::new();
        let mut symbol = symbols.iter();
        let mut code: u32 = 0;
        for (length, &count) in counts.iter().enumerate().skip(1) {
            for _ in 0..count {
                codes.push((*symbol.next().unwrap(), code, length as u32));
                code += 1;
            }
            code <<= 1;
        }
        Self {
            table: HuffmanTable::build(counts, symbols).unwrap(),
            codes,
        }
    }

    /// Random symbols with random lengths. If `is_wild`, also symbols that an
    /// 8-bit baseline scan does not have.
    pub(crate) fn random(random: &mut Random, is_dc: bool, is_wild: bool) -> Self {
        let mut symbols: Vec<u8> = (0..=255u8)
            .filter(|&symbol| match (is_dc, is_wild) {
                (true, _) => symbol < if is_wild { 18 } else { 12 },
                (false, true) => true,
                (false, false) => matches!(symbol, 0 | 0xF0) || matches!(symbol & 15, 1..=10),
            })
            .collect();
        for i in (1..symbols.len()).rev() {
            symbols.swap(i, random.below(i + 1));
        }
        if !random.one_in(3) {
            symbols.truncate(2 + random.below(symbols.len() - 1));
        }
        if !is_dc && !symbols.contains(&0) {
            symbols[0] = 0;
        }
        if is_dc && symbols.iter().all(|&symbol| symbol > 11) {
            symbols[0] = random.below(12) as u8;
        }
        // Split the space of codes at random places. One code stays free.
        let mut lengths: Vec<usize> = vec![0];
        while lengths.len() <= symbols.len() {
            let short: Vec<usize> = (0..lengths.len()).filter(|&i| lengths[i] < 16).collect();
            let at: usize = if random.one_in(2) {
                short[random.below(short.len())]
            } else {
                short[short.len() - 1]
            };
            lengths[at] += 1;
            lengths.push(lengths[at]);
        }
        lengths.sort_unstable();
        lengths.pop();
        let mut counts = [0u8; 17];
        for length in lengths {
            counts[length] += 1;
        }
        Self::new(&counts, &symbols)
    }
}

/// Puts bits together to entropy-coded bytes.
#[derive(Default)]
pub(crate) struct Writer {
    pub(crate) bytes: Vec<u8>,
    bits: u64,
    count: u32,
}

impl Writer {
    pub(crate) fn put(&mut self, value: u32, length: u32) {
        self.bits = self.bits << length | u64::from(value);
        self.count += length;
        while self.count >= 8 {
            self.count -= 8;
            let byte: u8 = (self.bits >> self.count) as u8;
            self.bytes.push(byte);
            if byte == 0xFF {
                self.bytes.push(0);
            }
        }
    }

    /// Fills the last byte with ones and puts a marker behind it.
    pub(crate) fn end(&mut self, marker: u8) {
        self.put(0x7F, 7);
        self.count = 0;
        self.bytes.extend([0xFF, marker]);
    }
}

/// An entropy-coded segment, its tables, and which pair of tables each block
/// of an MCU uses.
pub(crate) struct Scan {
    /// DC and AC of the first pair, DC and AC of the second
    pub(crate) codes: [Code; 4],
    pub(crate) unit: Vec<usize>,
    pub(crate) mcus: usize,
    /// Up to and with the marker behind it
    pub(crate) bytes: Vec<u8>,
}

impl Scan {
    /// Up to `most_blocks` blocks. If `has_overruns`, some of them go on behind
    /// their last place. Some scans have stretches of MCUs that only repeat the
    /// DC values before them.
    pub(crate) fn random(random: &mut Random, most_blocks: usize, has_overruns: bool) -> Self {
        let is_wild: bool = random.one_in(4);
        let codes: [Code; 4] = core::array::from_fn(|i| Code::random(random, i % 2 == 0, is_wild));
        let unit: Vec<usize> = match random.below(6) {
            0 => vec![0],
            1 => vec![0, 1, 1],
            2 => vec![0, 0, 0, 0, 1, 1],
            3 => vec![0, 0, 1, 1],
            4 => vec![0, 1],
            _ => (0..1 + random.below(10)).map(|_| random.below(2)).collect(),
        };
        let mcus: usize = 1 + random.below(most_blocks) / unit.len();
        let mean_length: usize = 1 + random.below(40);
        // Runs of ones make bytes that need a zero behind them.
        let ones: usize = [2, 4, 1_000_000][random.below(3)];
        let has_repeats: bool = random.one_in(3);
        let mut repeats: usize = 0;
        let mut writer = Writer::default();
        for block in 0..mcus * unit.len() {
            if block % unit.len() == 0 {
                repeats = match repeats {
                    0 | 1 if has_repeats && random.one_in(10) => {
                        let longest: usize = [100, 3000][random.below(2)];
                        1 + random.below(longest)
                    }
                    0 => 0,
                    count => count - 1,
                };
            }
            let magnitude = |random: &mut Random, size: u32| -> u32 {
                let bits: u32 = if random.one_in(ones) {
                    u32::MAX
                } else {
                    random.next() as u32
                };
                bits & ((1 << size) - 1)
            };
            let pair: usize = unit[block % unit.len()];
            let fits: Vec<&(u8, u32, u32)> = codes[2 * pair]
                .codes
                .iter()
                .filter(|code| code.0 < 16)
                .collect();
            let zero = fits.iter().find(|code| code.0 == 0 && repeats > 0);
            let &&(size, code, length) = zero.unwrap_or(&fits[random.below(fits.len())]);
            writer.put(code, length);
            writer.put(magnitude(random, u32::from(size)), u32::from(size));
            let ac: &[(u8, u32, u32)] = &codes[2 * pair + 1].codes;
            let end: (u8, u32, u32) = *ac.iter().find(|code| code.0 == 0).unwrap();
            let mut place: usize = 1;
            while place < 64 {
                let (symbol, code, length) = if repeats > 0 || random.one_in(mean_length) {
                    end
                } else {
                    ac[random.below(ac.len())]
                };
                let (run, size) = (usize::from(symbol >> 4), u32::from(symbol & 15));
                let is_end: bool = size == 0 && run != 15;
                let is_over: bool = place + run > 63 && !is_end;
                if is_over && !(has_overruns && random.one_in(200)) {
                    writer.put(end.1, end.2);
                    break;
                }
                writer.put(code, length);
                if is_end {
                    break;
                }
                writer.put(magnitude(random, size), size);
                place += run + 1;
            }
        }
        writer.end(0xD9);
        Self {
            codes,
            unit,
            mcus,
            bytes: writer.bytes,
        }
    }

    /// The DC and the AC table of a block of an MCU
    pub(crate) fn tables(&self, block: usize) -> (&HuffmanTable, &HuffmanTable) {
        let pair: usize = self.unit[block];
        (&self.codes[2 * pair].table, &self.codes[2 * pair + 1].table)
    }
}

/// Changes, removes or adds bytes of `bytes[begin..]`, but not the last two.
/// Says how.
pub(crate) fn damage(random: &mut Random, bytes: &mut Vec<u8>, begin: usize) -> &'static str {
    let length: usize = (bytes.len() - 2).saturating_sub(begin).max(1);
    let at: usize = (begin + random.below(length)).min(bytes.len() - 1);
    let most: usize = [8, 300][random.below(2)];
    let until: usize = (at + 1 + random.below(most)).min(bytes.len());
    match random.below(9) {
        0 => {
            for _ in 0..1 + random.below(8) {
                let at: usize = (begin + random.below(length)).min(bytes.len() - 1);
                bytes[at] = random.next() as u8;
            }
            "wrong bytes"
        }
        1 => {
            bytes[at] ^= 1 << random.below(8);
            "a wrong bit"
        }
        2 => {
            bytes[at] = 0xFF;
            "a marker"
        }
        3 => {
            bytes.drain(at..until);
            "bytes missing"
        }
        4 => {
            let more: Vec<u8> = (at..until).map(|_| random.next() as u8).collect();
            bytes.splice(at..at, more);
            "bytes too many"
        }
        5 => {
            bytes.truncate(at);
            "cut"
        }
        6 => {
            let part: Vec<u8> = bytes[at..until].to_vec();
            bytes.splice(at..at, part);
            "a part twice"
        }
        7 => {
            let fill: usize = 1 + random.below(20);
            bytes.splice(at..at, (0..fill).map(|_| 0xFF).chain([0]));
            "a run of 0xFF"
        }
        _ => {
            let value: u8 = [0, 0x55, 0x80, 0xFF][random.below(4)];
            bytes[at..until].fill(value);
            "a part of one value"
        }
    }
}

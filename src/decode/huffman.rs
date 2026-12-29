use alloc::format;
use alloc::sync::Arc;

use crate::common::error::{JpegError, Result};
use crate::common::huffman_table::HuffmanTable;
use crate::common::quant_table::ZIGZAG_ORDER;
use crate::common::types::ScanHeader;
use crate::decode::bitstream::{BitReader, BitSource};

/// Refuses a scan that reads DC values with a table that C refuses when the
/// scan starts (`JERR_BAD_HUFF_TABLE`, jdhuff.c:248-260): symbols go up to 15,
/// in lossless frames up to 16. A larger one asks for more bits than the reader
/// may hold, so its value would depend on how far the reader has read ahead
/// (P4-277). A missing table is reported where it is used.
pub(crate) fn check_dc_tables(
    scan: &ScanHeader,
    tables: &[Option<Arc<HuffmanTable>>; 4],
    is_lossless: bool,
) -> Result<()> {
    let largest: u8 = if is_lossless { 16 } else { 15 };
    for component in &scan.components {
        let index = usize::from(component.dc_table_index);
        let Some(table) = tables.get(index).and_then(|table| table.as_deref()) else {
            continue;
        };
        if let Some(symbol) = table.symbols().iter().find(|&&symbol| symbol > largest) {
            return Err(JpegError::CorruptData(format!(
                "DC Huffman table {index} has the symbol {symbol}, above {largest}"
            )));
        }
    }
    Ok(())
}

/// Sign-extend a Huffman extra-bits value (JPEG Figure F.12).
/// Uses the same branchless formula as C libjpeg-turbo's HUFF_EXTEND:
///   result = x + (((x - (1 << (s-1))) >> 31) & ((-1 << s) + 1))
/// This correctly handles all category sizes 1-15 without overflow,
/// which is needed for 12-bit JPEG where DC categories reach 15.
/// Category 16 (lossless 16-bit) is handled separately in decode_dc_from.
/// Callers must ensure `size` is in `1..=15` (the category-0 / category-16
/// paths are handled before reaching here); we still clamp defensively so a
/// malformed Huffman table can't panic the shifts.
#[inline(always)]
fn extend(value: u16, size: u8) -> i16 {
    if !(1..=15).contains(&size) {
        return value as i16;
    }
    let x = value as i32;
    let s = size as i32;
    let threshold = 1i32 << (s - 1);
    let sign_mask = (x - threshold) >> 31;
    let offset = sign_mask & ((-1i32 << s) + 1);
    (x + offset) as i16
}

#[inline(always)]
pub fn decode_dc_coefficient(reader: &mut BitReader, table: &HuffmanTable) -> Result<i16> {
    decode_dc_from(reader, table)
}

/// [`decode_dc_coefficient`] over any [`BitSource`], so one body serves both
/// a [`BitReader`] and a register-resident
/// [`crate::decode::bitstream::HotBits`] cursor (the latter in
/// `McuDecoder::decode_block`; the 12-bit, lossless and progressive DC paths
/// use the `BitReader` wrappers).
#[inline(always)]
pub(crate) fn decode_dc_from<R: BitSource>(reader: &mut R, table: &HuffmanTable) -> Result<i16> {
    let peek = reader.peek_bits(16);
    let (s, l) = table.lookup_fast(peek);

    let (category, code_len) = if l > 0 {
        (s, l)
    } else {
        table
            .lookup(peek)
            .inspect_err(|_| reader.note_failed_lookup())?
    };
    reader.skip_bits(code_len);

    if category == 0 {
        return Ok(0);
    }

    // Category 16 is a special case for 16-bit lossless JPEG (ITU-T T.81):
    // it always represents the value 32768 without reading any extra bits.
    if category == 16 {
        return Ok(-32768i16);
    }

    let extra_bits = reader.read_bits(category);
    Ok(extend(extra_bits, category))
}

// A nine-bit prefix covers a two-bit DC magnitude and a four-bit EOB
// with the standard luminance table. Each component uses a 512-byte table.
const BLOCK_PREFIX_BITS: u8 = 9;
const BLOCK_PREFIXES: usize = 1 << BLOCK_PREFIX_BITS;

/// One lookup for a short DC difference immediately followed by EOB (#793).
/// The ordinary DC and AC lookups stay on the general path. This table is
/// private to a scan because both Huffman tables can change at the next SOS.
pub(super) struct DcOnlyTable {
    entries: [u8; BLOCK_PREFIXES],
}

impl DcOnlyTable {
    pub(super) fn for_scan(
        dc: &HuffmanTable,
        ac: &HuffmanTable,
        blocks: usize,
        bytes: usize,
    ) -> Option<Self> {
        // Skip small scans to amortize building 512 entries. A second
        // lookup on misses costs time on detailed photos, so only try
        // scans averaging at most two compressed bytes per source block.
        // This is a cost estimate, never a validity check.
        if blocks < 1024 || bytes.div_ceil(2) > blocks {
            return None;
        }

        let mut entries = [0u8; BLOCK_PREFIXES];
        for (prefix, entry) in entries.iter_mut().enumerate() {
            let peek = (prefix as u16) << (16 - BLOCK_PREFIX_BITS);
            let (packed, category, code_len) = dc.lookup_combined(peek);
            // DC tables also have accelerated entries. Categories 0..=3
            // have a signed difference in -7..=7, so four bits suffice.
            let dc_bits = if category == 0 {
                code_len
            } else {
                (packed & 15) as u8
            };
            if dc_bits == 0 || category > 3 || dc_bits >= BLOCK_PREFIX_BITS {
                continue;
            }
            let (symbol, eob_bits) = ac.lookup_fast(peek << dc_bits);
            let total = dc_bits + eob_bits;
            if symbol == 0 && eob_bits != 0 && total <= BLOCK_PREFIX_BITS {
                // High nibble: signed difference. Low nibble: bits to
                // consume. Zero is a miss, even for a DC difference of zero.
                let difference = (packed >> 8) as u8;
                *entry = (difference << 4) | total;
            }
        }
        Some(Self { entries })
    }

    #[inline(always)]
    pub(super) fn try_decode(&self, reader: &mut BitReader<'_>) -> Option<i16> {
        // At least one prefix bit is EOB. The ordinary decoder needs
        // a 16-bit lookahead after up to eight DC bits. Close to a refill,
        // let it handle the cursor and marker state exactly as usual.
        if reader.bits_left() < 16 + BLOCK_PREFIX_BITS - 1 {
            return None;
        }
        let entry = self.entries[usize::from(reader.peek_bits(16) >> (16 - BLOCK_PREFIX_BITS))];
        if entry == 0 {
            return None;
        }
        reader.skip_bits(entry & 15);
        Some(i16::from((entry as i8) >> 4))
    }
}

#[inline(always)]
pub fn decode_ac_coefficients(
    reader: &mut BitReader,
    table: &HuffmanTable,
    coeffs: &mut [i16; 64],
) -> Result<()> {
    decode_ac_from(reader, table, coeffs)
}

/// [`decode_ac_coefficients`] over any [`BitSource`]; see [`decode_dc_from`].
#[inline(always)]
pub(crate) fn decode_ac_from<R: BitSource>(
    reader: &mut R,
    table: &HuffmanTable,
    coeffs: &mut [i16; 64],
) -> Result<()> {
    let mut index: usize = 1;

    while index < 64 {
        let peek: u16 = reader.peek_bits(16);
        let (ac_entry, s, l) = table.lookup_combined(peek);

        // Fast AC path: the table pre-computed the sign-extended coefficient.
        if ac_entry != 0 {
            let total_bits: u8 = (ac_entry & 0x0F) as u8;
            let run: usize = ((ac_entry >> 4) & 0x0F) as usize;
            let coeff: i16 = ac_entry >> 8;

            index += run;
            reader.skip_bits(total_bits);
            // libjpeg-turbo's `jpeg_natural_order` is declared as
            // `[DCTSIZE2 + 16]` with the trailing 16 entries all set to
            // 63 (jutils.c "extra entries for safety in decoder"). When
            // a malformed AC stream advances past index 63 via a
            // run-length skip, libjpeg writes to coeff[63] (via the
            // natural-order padding) and the for-loop guard `k <= Se`
            // exits on the next iteration. Mirror that here so a 16×16
            // baseline RGB fixture from `fuzz_decode_diff_c` (which
            // previously decoded with achromatic output because the
            // hard bounds check fired mid-Cb/Cr block and the lenient
            // path zero-filled the rest) now matches djpeg's output.
            if index >= 64 {
                coeffs[63] = coeff;
                return Ok(());
            }
            // Safe indexing (P4-141 criterion 5): entropy-stream handling is
            // the largest attack surface, so it should not rely on `unsafe`.
            // Both bounds are already established -- `index < 64` by the guard
            // directly above, and every ZIGZAG_ORDER entry is < 64 by
            // construction -- so the checks are provably redundant and the
            // optimiser elides them. Measured: no decode throughput change.
            let natural: usize = ZIGZAG_ORDER[index];
            coeffs[natural] = coeff;
            index += 1;
            continue;
        }

        if l > 0 {
            // Normal fast path: EOB, ZRL, or codes whose total bits exceed
            // LOOKUP_BITS (magnitude needs a separate read_bits call).
            let bit_size: u8 = s & 0x0F;
            let run_length: usize = (s >> 4) as usize;

            if bit_size == 0 {
                reader.skip_bits(l);
                if run_length == 15 {
                    index += 16;
                    continue;
                }
                // libjpeg-turbo's `decode_mcu_slow` (jdhuff.c) treats
                // any (s=0, r!=15) symbol as end-of-block, not just
                // r=0. Symbols 0x10..0xE0 (run=1..14, size=0) are
                // undefined in the JPEG spec, but libjpeg silently
                // EOBs out of the band rather than erroring. Match that
                // — required for drop-in agreement on adversarial
                // baseline AC streams from `fuzz_decode_diff_c`.
                return Ok(());
            }

            index += run_length;
            reader.skip_bits(l);
            let extra_bits: u16 = reader.read_bits(bit_size);
            // Same libjpeg soft-landing as the fast AC path above.
            if index >= 64 {
                coeffs[63] = extend(extra_bits, bit_size);
                return Ok(());
            }
            // Safe indexing -- see the note on the fast AC path above.
            let natural: usize = ZIGZAG_ORDER[index];
            coeffs[natural] = extend(extra_bits, bit_size);
            index += 1;
        } else {
            // Slow path: code longer than LOOKUP_BITS.
            let (symbol, code_len) = table
                .lookup(peek)
                .inspect_err(|_| reader.note_failed_lookup())?;
            reader.skip_bits(code_len);

            let run_length: usize = (symbol >> 4) as usize;
            let bit_size: u8 = symbol & 0x0F;

            if bit_size == 0 {
                if run_length == 15 {
                    index += 16;
                    continue;
                }
                // Treat any (s=0, r!=15) as EOB — see fast-path comment
                // above. Mirrors libjpeg-turbo's `decode_mcu_slow` for
                // the slow Huffman path.
                return Ok(());
            }

            index += run_length;
            let extra_bits: u16 = reader.read_bits(bit_size);
            // Same libjpeg soft-landing as the fast AC paths above.
            if index >= 64 {
                coeffs[63] = extend(extra_bits, bit_size);
                return Ok(());
            }
            coeffs[ZIGZAG_ORDER[index]] = extend(extra_bits, bit_size);
            index += 1;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::decode_dc_coefficient;
    use crate::common::huffman_table::HuffmanTable;
    use crate::common::tables::{DC_LUMINANCE_BITS, DC_LUMINANCE_VALUES};
    use crate::decode::bitstream::BitReader;

    /// Issue #793: check every 16-bit prefix for the standard tables, with
    /// enough trailing bits for both lookaheads. A miss consumes nothing.
    #[test]
    fn buffered_dc_only_matches_separate_huffman_lookups() {
        use crate::common::huffman_table::std_huffman_tables;
        use crate::decode::bitstream::BitReaderState;

        let tables = std_huffman_tables();
        for pair in 0..2 {
            let dc = &tables[pair];
            let ac = &tables[pair + 2];
            let table = super::DcOnlyTable::for_scan(dc, ac, 562_500, 590_000).unwrap();
            let mut hits = 0;
            // Miri interprets each lookup, so sample the whole range there.
            let step = if cfg!(miri) { 257 } else { 1 };
            for prefix in (0..=u16::MAX).step_by(step) {
                let state = BitReaderState {
                    pos: 0,
                    bit_buffer: (u64::from(prefix) << 16) | 0xa55a,
                    bits_left: 32,
                    stuffed_bits: 0,
                    insufficient: false,
                };
                let mut probe = BitReader::resume_windowed(&[], state, false);
                let mut ordinary = BitReader::resume_windowed(&[], state, false);
                if let Some(diff) = table.try_decode(&mut probe) {
                    hits += 1;
                    assert_eq!(diff, decode_dc_coefficient(&mut ordinary, dc).unwrap());
                    let mut block = [0; 64];
                    super::decode_ac_coefficients(&mut ordinary, ac, &mut block).unwrap();
                    assert_eq!(block, [0; 64]);
                }
                assert_eq!(probe.state().bits_left, ordinary.state().bits_left);
                assert!(!probe.starved());
            }
            if cfg!(miri) {
                assert!(hits > 0);
            } else {
                // Annex K luma lengths (DC code + magnitude + EOB) for
                // categories 0..=2 are 6, 8 and 9. Chroma 0..=3 uses
                // 4, 5, 6 and 8. Include all 2^category magnitude values.
                let lengths: &[u32] = if pair == 0 { &[6, 8, 9] } else { &[4, 5, 6, 8] };
                let expected: usize = lengths
                    .iter()
                    .enumerate()
                    .map(|(category, &bits)| (1 << category) * (1 << (16 - bits)))
                    .sum();
                assert_eq!(hits, expected);
            }
        }
    }

    /// Issue #793: a short prefix still needs both lookaheads. In particular,
    /// keep the normal refill if the AC peek could starve a windowed reader.
    #[test]
    fn buffered_block_respects_lookahead_and_marker_boundaries() {
        use crate::common::huffman_table::std_huffman_tables;
        use crate::decode::bitstream::BitReaderState;

        let tables = std_huffman_tables();
        let reader = |bits_left, bit_buffer, stuffed_bits| {
            BitReader::resume_windowed(
                &[],
                BitReaderState {
                    pos: 0,
                    bit_buffer,
                    bits_left,
                    stuffed_bits,
                    insufficient: false,
                },
                false,
            )
        };
        let table = |dc: &HuffmanTable, ac: &HuffmanTable| {
            super::DcOnlyTable::for_scan(dc, ac, 562_500, 590_000).unwrap()
        };
        let luma = table(&tables[0], &tables[2]);
        // Luma DC 0 (00) and EOB (1010), either side of the refill guard.
        for count in [23, 24] {
            let mut bits = reader(count, 0b001010 << (count - 6), 0);
            let diff = luma.try_decode(&mut bits);
            assert_eq!(diff, (count == 24).then_some(0));
            assert_eq!(bits.state().bits_left, if count == 24 { 18 } else { 23 });
            assert!(!bits.starved());
        }

        // Chroma DC 0 (00) is real, but the EOB (00) consumes stuffed bits.
        let mut bits = reader(26, 0, 24);
        assert!(!bits.insufficient_data());
        assert_eq!(table(&tables[1], &tables[3]).try_decode(&mut bits), Some(0));
        assert!(bits.insufficient_data());

        // A zero-padded nine-bit prefix must not match a ten-bit block.
        let mut lengths = [0; 17];
        lengths[1] = 1;
        let dc = HuffmanTable::build(&lengths, &[0]).unwrap();
        let mut long_code = [0; 17];
        long_code[9] = 1;
        let ac = HuffmanTable::build(&long_code, &[0]).unwrap();
        let mut bits = reader(32, 0, 0);
        assert_eq!(table(&dc, &ac).try_decode(&mut bits), None);
        assert_eq!(bits.state().bits_left, 32);

        // A malformed DC symbol with a nonzero run can also have a packed
        // AC coefficient. The ordinary DC decoder must handle it instead.
        let invalid_dc = HuffmanTable::build(&lengths, &[0x11]).unwrap();
        let mut bits = reader(32, 0, 0);
        assert_eq!(table(&invalid_dc, &tables[3]).try_decode(&mut bits), None);
        assert_eq!(bits.state().bits_left, 32);
    }

    /// Issue #793: a dense photo must not pay for extra Huffman lookups
    /// on every block. The two 1080p fixtures use the same MCU grid.
    #[test]
    fn only_large_sparse_scans_build_the_short_block_table() {
        use crate::common::huffman_table::std_huffman_tables;
        let tables = std_huffman_tables();
        let enabled = |blocks, bytes| {
            super::DcOnlyTable::for_scan(&tables[0], &tables[2], blocks, bytes).is_some()
        };
        let blocks = 120 * 68 * 6;
        let photo = include_bytes!("../../tests/fixtures/photo_1920x1080_420.jpg");
        let graphic = include_bytes!("../../tests/fixtures/graphic_1920x1080_420.jpg");
        assert!(!enabled(blocks, photo.len()));
        assert!(enabled(blocks, graphic.len()));
        assert!(!enabled(12, 12));
    }

    // P4-254: no luminance DC code starts with nine 1-bits, but libjpeg's
    // bit-by-bit decode only rules a code out after 16 bits. When fewer than
    // 16 of them are data, it reads stuffed bits first (JWRN_HIT_MARKER).

    #[test]
    fn failed_lookup_that_needs_stuffed_bits_marks_the_segment_short() {
        let table = HuffmanTable::build(&DC_LUMINANCE_BITS, &DC_LUMINANCE_VALUES).unwrap();
        // Four bits consumed, then twelve 1-bits and EOI.
        let data = [0x0Fu8, 0xFF, 0x00, 0xFF, 0xD9];
        let mut reader = BitReader::new(&data);
        let _ = reader.read_bits(4);
        assert!(decode_dc_coefficient(&mut reader, &table).is_err());
        assert!(
            reader.insufficient_data(),
            "the decision needed stuffed bits"
        );
    }

    #[test]
    fn failed_lookup_on_data_alone_is_corruption_not_a_short_segment() {
        let table = HuffmanTable::build(&DC_LUMINANCE_BITS, &DC_LUMINANCE_VALUES).unwrap();
        // The same, but sixteen data bits follow, so the code is invalid data.
        let data = [0x0Fu8, 0xFF, 0x00, 0xF0, 0xFF, 0xD9];
        let mut reader = BitReader::new(&data);
        let _ = reader.read_bits(4);
        assert!(decode_dc_coefficient(&mut reader, &table).is_err());
        assert!(!reader.insufficient_data(), "every bit examined was data");
    }
}

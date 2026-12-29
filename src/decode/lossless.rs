use crate::common::error::{DecodeWarning, JpegError, Result};
use crate::common::huffman_table::HuffmanTable;
use crate::common::try_alloc::try_with_capacity;
use crate::decode::bitstream::{check_segment_end, short_segment_error, BitReader};
use crate::decode::huffman::check_dc_tables;
use crate::decode::marker::JpegMetadata;
#[allow(unused_imports)]
use alloc::format;
use alloc::vec::Vec;

/// Lossless JPEG decoding (SOF3).
///
/// Implements prediction and undifferencing for lossless JPEG
/// as specified in ITU-T T.81 sections 14-15.
/// Apply one of 7 lossless predictors.
///
/// ra = left, rb = above, rc = upper-left (diagonal).
pub fn predict(psv: u8, ra: i32, rb: i32, rc: i32) -> i32 {
    match psv {
        1 => ra,
        2 => rb,
        3 => rc,
        4 => ra + rb - rc,
        5 => ra + ((rb - rc) >> 1),
        6 => rb + ((ra - rc) >> 1),
        7 => (ra + rb) >> 1,
        _ => 0,
    }
}

/// Undifference a row of lossless-coded samples.
///
/// Converts difference values (from Huffman decoding) back to pixel values
/// using the selected predictor.
pub fn undifference_row(
    diffs: &[i16],
    prev_row: Option<&[u16]>,
    output: &mut [u16],
    psv: u8,
    precision: u8,
    point_transform: u8,
    is_first_row: bool,
) {
    let row = &mut output[..diffs.len()];
    for (sample, &diff) in row.iter_mut().zip(diffs) {
        *sample = diff as u16;
    }
    let previous = if is_first_row || row.is_empty() {
        None
    } else {
        Some(prev_row.expect("caller must provide prev_row for non-first rows"))
    };
    reconstruct(row, previous, 1, psv, precision, point_transform);
}

/// Reconstruct interleaved differences directly in the destination row.
/// The first pixel uses the pixel above, or the midpoint after a reset.
/// Like jdlossls.c, keep the full 16-bit sum until the output conversion.
pub(crate) fn reconstruct(
    row: &mut [u16],
    previous: Option<&[u16]>,
    components: usize,
    psv: u8,
    precision: u8,
    point_transform: u8,
) {
    if row.is_empty() {
        return;
    }
    let Some(above) = previous else {
        // Clamp even for unvalidated calls to the public single-plane
        // helper (issue #382). The precision APIs validate Al < precision.
        let init_shift = (precision as i32)
            .saturating_sub(point_transform as i32)
            .saturating_sub(1)
            .clamp(0, 31);
        let initial = (1u32 << init_shift) as u16;
        for value in &mut row[..components] {
            *value = value.wrapping_add(initial);
        }
        add_left(row, components);
        return;
    };
    if psv == 2 {
        let above = &above[..row.len()];
        for (sample, &up) in row.iter_mut().zip(above) {
            *sample = sample.wrapping_add(up);
        }
        return;
    }
    for c in 0..components {
        row[c] = row[c].wrapping_add(above[c]);
    }
    if psv == 1 {
        add_left(row, components);
        return;
    }
    for i in components..row.len() {
        let left = row[i - components] as i32;
        let up = above[i] as i32;
        let diagonal = above[i - components] as i32;
        row[i] = row[i].wrapping_add(predict(psv, left, up, diagonal) as u16);
    }
}

#[inline]
fn add_left(row: &mut [u16], components: usize) {
    // A constant pixel stride lets the compiler keep the running
    // sums in registers instead of reloading the last pixel.
    fn accumulate<const N: usize>(row: &mut [u16]) {
        let mut left = [0u16; N];
        for pixel in row.chunks_exact_mut(N) {
            for c in 0..N {
                left[c] = left[c].wrapping_add(pixel[c]);
                pixel[c] = left[c];
            }
        }
    }
    match components {
        1 => return accumulate::<1>(row),
        3 => return accumulate::<3>(row),
        _ => {}
    }
    for i in components..row.len() {
        row[i] = row[i].wrapping_add(row[i - components]);
    }
}

/// A single interleaved SOF3 scan. The caller supplies the row storage
/// and retains the previous row until prediction has completed.
pub(crate) struct HuffmanRows<'a> {
    reader: BitReader<'a>,
    tables: Vec<&'a HuffmanTable>,
    restart_rows: Option<usize>,
    width: usize,
    height: usize,
    predictor: u8,
    precision: u8,
    point_transform: u8,
}

impl<'a> HuffmanRows<'a> {
    pub(crate) fn new(data: &'a [u8], metadata: &'a JpegMetadata) -> Result<Self> {
        let frame = &metadata.frame;
        let scan = &metadata.scan;
        let width = usize::from(frame.width);
        let components = frame.components.len();
        // Both precision entry points used to index beyond a partial
        // SOS (#382, P4-75). Require a table for every frame component.
        if scan.components.len() < components || components == 0 {
            return Err(JpegError::CorruptData(format!(
                "lossless {components}-component frame has a SOS listing {} component(s); all {components} must be present in a single interleaved scan",
                scan.components.len()
            )));
        }
        check_dc_tables(scan, &metadata.dc_huffman_tables, true)?;
        let mut tables = try_with_capacity(components, "lossless DC tables")?;
        for entry in scan.components.iter().take(components) {
            let index = usize::from(entry.dc_table_index);
            let table = metadata
                .dc_huffman_tables
                .get(index)
                .and_then(|t| t.as_deref())
                .ok_or_else(|| JpegError::CorruptData(format!("missing DC table {index}")))?;
            tables.push(table);
        }
        Ok(Self {
            reader: BitReader::new(&data[metadata.entropy_data_offset..]),
            tables,
            restart_rows: restart_interval_rows(metadata.restart_interval, width)?,
            width,
            height: usize::from(frame.height),
            predictor: scan.spec_start,
            precision: frame.precision,
            point_transform: scan.succ_low,
        })
    }

    pub(crate) fn read_row(
        &mut self,
        y: usize,
        row: &mut [u16],
        previous: Option<&[u16]>,
        lenient: bool,
        warnings: &mut Vec<DecodeWarning>,
    ) -> Result<()> {
        let restart = self
            .restart_rows
            .is_some_and(|n| y != 0 && y.is_multiple_of(n));
        if restart {
            self.reader.reset();
        }
        // A consumed RST starts a fresh segment. Check for a short row
        // only after reset (jddiffct.c and jdlhuff.c, P4-254).
        let short = self.reader.insufficient_data();
        if short {
            row.fill(0);
        } else {
            decode_differences(&mut self.reader, &self.tables, row, self.precision)
                .map_err(|e| short_segment_error(&self.reader, e))?;
        }
        check_segment_end(
            &self.reader,
            short,
            lenient,
            y * self.width,
            self.width * self.height,
            warnings,
        )?;
        reconstruct(
            row,
            if restart || short { None } else { previous },
            self.tables.len(),
            self.predictor,
            self.precision,
            self.point_transform,
        );
        Ok(())
    }
}

fn decode_differences(
    reader: &mut BitReader<'_>,
    tables: &[&HuffmanTable],
    row: &mut [u16],
    precision: u8,
) -> Result<()> {
    if precision > 8 {
        for pixel in row.chunks_exact_mut(tables.len()) {
            for (value, table) in pixel.iter_mut().zip(tables) {
                *value = decode_long(reader, table)? as u16;
            }
        }
        return Ok(());
    }
    // Commit the entropy cursor once per scanline. Drop writes the
    // state back on errors as well, before the segment check.
    let mut bits = crate::decode::bitstream::HotBits::new(reader);
    // Interleaved RGB often uses one DC table for the entire scan.
    // Keep a single inner loop for that case and grayscale.
    let first = tables[0];
    if tables[1..].iter().all(|table| core::ptr::eq(*table, first)) {
        for value in row {
            *value = decode_dc_wide::<true>(&mut bits, first)? as u16;
        }
        return Ok(());
    }
    for pixel in row.chunks_exact_mut(tables.len()) {
        for (value, table) in pixel.iter_mut().zip(tables) {
            *value = decode_dc_wide::<true>(&mut bits, table)? as u16;
        }
    }
    Ok(())
}

// With large magnitudes, the long-code path and byte refill are
// both common. Keep them out of the interleaved pixel loop.
#[inline(never)]
fn decode_long(reader: &mut BitReader<'_>, table: &HuffmanTable) -> Result<i16> {
    decode_dc_wide::<false>(reader, table)
}

#[inline(always)]
fn decode_dc_wide<const SHORT: bool>(
    reader: &mut impl crate::decode::bitstream::BitSource,
    table: &HuffmanTable,
) -> Result<i16> {
    let peek = reader.peek_bits(16);
    // A short DC category is encoded like a zero-run AC value. The
    // same ten-bit entry already contains the extended magnitude.
    // A symbol above 15 is never eligible, even if its low nibble fits.
    let (packed, s, l) = table.lookup_combined(peek);
    if SHORT && packed != 0 && s < 16 {
        reader.skip_bits((packed & 15) as u8);
        return Ok(packed >> 8);
    }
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
    // A corrupt DHT can carry any symbol value; C rejects DC symbols above
    // 16 when building the table (jdhuff.c, JERR_BAD_HUFF_TABLE). Found by
    // fuzz_decompress_precision (issue #382): category >= 32 overflows the
    // sign-extension shift below.
    if category > 16 {
        return Err(JpegError::CorruptData(format!(
            "lossless DC category {} exceeds 16 (bogus Huffman table)",
            category
        )));
    }
    let extra_bits = reader.read_bits(category);
    if extra_bits >= 1u16.wrapping_shl(category as u32 - 1) {
        Ok(extra_bits as i16)
    } else {
        Ok(((-1i32 << category as i32) + 1 + extra_bits as i32) as i16)
    }
}

/// The number of MCU rows in each restart interval of a lossless scan, or
/// `None` when the scan has no restart interval.
///
/// T.81 H.1.1 requires a lossless restart interval to be a whole number of
/// MCU rows, and libjpeg refuses any other with `JERR_BAD_RESTART`
/// (`jddiffct.c` `start_input_pass`). Accepting one would restart
/// prediction in the middle of a row. At the start of each interval a
/// decoder consumes the RSTn marker and predicts as on the first row of the
/// scan (T.81 H.1.2.1; `jddiffct.c` `process_restart`).
pub(crate) fn restart_interval_rows(
    restart_interval: u16,
    mcus_per_row: usize,
) -> Result<Option<usize>> {
    let interval: usize = usize::from(restart_interval);
    if interval == 0 || mcus_per_row == 0 {
        return Ok(None);
    }
    if !interval.is_multiple_of(mcus_per_row) {
        // C's `JERR_BAD_RESTART` text (`jerror.h`), verbatim.
        return Err(JpegError::CorruptData(format!(
            "Invalid restart interval {interval}; must be an integer multiple of the \
             number of MCUs in an MCU row ({mcus_per_row})"
        )));
    }
    Ok(Some(interval / mcus_per_row))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_differences_do_not_read_the_magnitude_twice() {
        use crate::decode::bitstream::BitSource;
        struct FixedBits {
            available: u8,
            reads: u8,
        }
        impl BitSource for FixedBits {
            fn bits_left(&self) -> u8 {
                self.available
            }
            fn bit_buffer(&self) -> u64 {
                0b0101_1100_0000_0000_0000_0000
            }
            fn set_bits_left(&mut self, left: u8) {
                self.available = left;
            }
            fn refill(&mut self, _: u8) {
                panic!("enough buffered bits");
            }
            fn note_failed_lookup(&mut self) {
                panic!("valid code");
            }
            fn read_bits(&mut self, _: u8) -> u16 {
                self.reads += 1;
                0
            }
        }
        let mut counts = [0; 17];
        counts[1] = 1;
        let table = HuffmanTable::build(&counts, &[3]).unwrap();
        let mut bits = FixedBits {
            available: 24,
            reads: 0,
        };
        assert_eq!(decode_dc_wide::<true>(&mut bits, &table).unwrap(), 5);
        assert_eq!(bits.reads, 0);
        assert_eq!(bits.available, 20);
    }

    #[test]
    fn category_sixteen_has_no_magnitude_and_larger_symbols_are_refused() {
        let mut counts = [0; 17];
        counts[1] = 1;
        for category in [16, 17, 33, 255] {
            let table = HuffmanTable::build(&counts, &[category]).unwrap();
            let mut reader = BitReader::new(&[0b0101_1111, 0x00, 0x34, 0x56]);
            let value = decode_dc_wide::<true>(&mut reader, &table);
            if category == 16 {
                assert_eq!(value.unwrap(), i16::MIN);
            } else {
                assert!(matches!(value, Err(JpegError::CorruptData(_))));
            }
            assert_eq!(reader.read_bits(7), 0x5f);
        }
    }

    #[test]
    fn interleaved_history_uses_the_same_channel_on_each_side() {
        for components in 1..=4 {
            let previous: Vec<u16> = (0..13 * components)
                .map(|i| (i * 9117 + 67) as u16)
                .collect();
            let diffs: Vec<u16> = (0..13 * components)
                .map(|i| (i * 42917 + 145) as u16)
                .collect();
            for psv in 1..=7 {
                let mut got = diffs.clone();
                reconstruct(&mut got, Some(&previous), components, psv, 16, 0);
                for c in 0..components {
                    let mut left = 0i32;
                    let mut diagonal = 0i32;
                    for x in 0..13 {
                        let i = x * components + c;
                        let above = i32::from(previous[i]);
                        let prediction = if x == 0 {
                            above
                        } else {
                            predict(psv, left, above, diagonal)
                        };
                        left = i32::from(diffs[i].wrapping_add(prediction as u16));
                        diagonal = above;
                        assert_eq!(
                            i32::from(got[i]),
                            left,
                            "{components} components, predictor {psv}, x={x}, c={c}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn restart_interval_rows_requires_whole_mcu_rows() {
        assert_eq!(restart_interval_rows(0, 33).unwrap(), None);
        assert_eq!(restart_interval_rows(33, 33).unwrap(), Some(1));
        assert_eq!(restart_interval_rows(66, 33).unwrap(), Some(2));
        assert_eq!(restart_interval_rows(65535, 1).unwrap(), Some(65535));
        assert_eq!(restart_interval_rows(7, 0).unwrap(), None);
        assert!(matches!(
            restart_interval_rows(10, 33),
            Err(JpegError::CorruptData(_))
        ));
        assert!(restart_interval_rows(34, 33).is_err());
    }

    #[test]
    fn all_7_predictors_produce_valid_output() {
        for psv in 1..=7 {
            let ra = 100i32;
            let rb = 110;
            let rc = 105;
            let pred = predict(psv, ra, rb, rc);
            assert!((0..512).contains(&pred), "predictor {psv} gave {pred}");
        }
    }

    #[test]
    fn predictor_1_is_left() {
        assert_eq!(predict(1, 100, 200, 150), 100);
    }

    #[test]
    fn predictor_2_is_above() {
        assert_eq!(predict(2, 100, 200, 150), 200);
    }

    #[test]
    fn predictor_4_is_ra_plus_rb_minus_rc() {
        assert_eq!(predict(4, 100, 200, 150), 150);
    }

    #[test]
    fn predictor_7_is_average() {
        assert_eq!(predict(7, 100, 200, 150), 150);
    }

    #[test]
    fn undifference_first_row() {
        let diffs = [10i16, 5, -3, 2];
        let mut output = [0u16; 4];
        undifference_row(&diffs, None, &mut output, 1, 8, 0, true);
        // initial = 1 << (8 - 0 - 1) = 128
        assert_eq!(output[0], (10 + 128) as u16); // 138
        assert_eq!(output[1], (5 + 138) as u16); // 143
        assert_eq!(output[2], ((-3i32 + 143) & 255) as u16); // 140
        assert_eq!(output[3], ((2 + 140) & 255) as u16); // 142
    }

    #[test]
    fn undifference_second_row_predictor_2() {
        let prev = [100u16, 110, 120, 130];
        let diffs = [5i16, -10, 3, 0];
        let mut output = [0u16; 4];
        undifference_row(&diffs, Some(&prev), &mut output, 2, 8, 0, false);
        // First pixel: pred = prev[0] = 100
        assert_eq!(output[0], 105);
        // Remaining: pred = prev[x] (predictor 2 = above)
        assert_eq!(output[1], 100); // -10 + 110
        assert_eq!(output[2], 123); // 3 + 120
        assert_eq!(output[3], 130); // 0 + 130
    }
}

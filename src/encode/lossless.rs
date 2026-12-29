//! Row prediction shared by SOF3 and SOF11. Input is interleaved in scan
//! order, so a horizontal neighbour is exactly one pixel behind in the slice.
use crate::common::error::{JpegError, Result};
use crate::common::layout::checked_span;
use crate::common::try_alloc::{try_filled_vec, try_reserved_vec};
use crate::decode::lossless::predict;
use crate::encode::arithmetic::ArithEncoder;
use crate::encode::huff_opt;
use crate::encode::huffman_encode::{build_huff_table, BitWriter, HuffTable};
use crate::encode::marker_writer;
use alloc::{format, vec::Vec};

/// The fixed wide format signals two identical DC tables for color.
const EXT_BITS: [u8; 17] = [0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0];
const EXT_VALUES: [u8; 17] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];

pub(crate) struct LosslessScan {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) components: usize,
    pub(crate) precision: u8,
    pub(crate) predictor: u8,
    pub(crate) point_transform: u8,
    pub(crate) restart_interval: u16,
}

impl LosslessScan {
    /// Callers have checked the predictor, precision, component count,
    /// nonzero geometry and (if present) row-aligned restart interval.
    pub(crate) fn sample_count(&self) -> Result<usize> {
        if self.width > u16::MAX as usize || self.height > u16::MAX as usize {
            return Err(JpegError::CorruptData(format!(
                "JPEG dimensions must be <= 65535, got {}x{}",
                self.width, self.height
            )));
        }
        checked_span(
            &[self.width, self.height, self.components],
            "lossless encode samples",
        )
    }

    /// Match jclossls.c. Shift both the sample and neighbours before
    /// prediction, then store the raw signed difference as an i16. Folding
    /// at the frame precision instead would change the Huffman categories.
    fn differences<T: Copy + Into<i32>>(&self, row: &[T], above: Option<&[T]>, dst: &mut [i16]) {
        let nc = self.components;
        let pt = self.point_transform;
        let sample = |v: T| v.into() >> pt;
        let midpoint = 1 << (self.precision - pt - 1);
        let (first, rest) = dst.split_at_mut(nc);
        for c in 0..nc {
            let prediction = above.map_or(midpoint, |up| sample(up[c]));
            first[c] = (sample(row[c]) - prediction) as i16;
        }

        // The first row of each restart interval always uses predictor 1.
        // The two single-neighbour cases can subtract entire slices.
        let tail = &row[nc..];
        let psv = if above.is_none() { 1 } else { self.predictor };
        if psv == 1 || psv == 2 {
            let reference = if psv == 1 { row } else { &above.unwrap()[nc..] };
            for ((out, &x), &neighbour) in rest.iter_mut().zip(tail).zip(reference) {
                *out = (sample(x) - sample(neighbour)) as i16;
            }
        } else {
            let up = above.unwrap();
            for ((((out, &x), &a), &b), &c) in
                rest.iter_mut().zip(tail).zip(row).zip(&up[nc..]).zip(up)
            {
                *out = (sample(x) - predict(psv, sample(a), sample(b), sample(c))) as i16;
            }
        }
    }

    fn rows<'a, T: Copy + Into<i32> + 'a>(
        &self,
        rows: impl ExactSizeIterator<Item = &'a [T]>,
        scratch: &mut [i16],
        mut emit: impl FnMut(&[i16], bool),
    ) {
        let interval = usize::from(self.restart_interval) / self.width;
        let mut above = None;
        debug_assert_eq!(rows.len(), self.height);
        for (y, row) in rows.enumerate() {
            debug_assert_eq!(row.len(), scratch.len());
            let restart = interval != 0 && y != 0 && y.is_multiple_of(interval);
            if restart {
                above = None;
            }
            self.differences(row, above, scratch);
            emit(scratch, restart);
            above = Some(row);
        }
    }

    fn scratch(&self) -> Result<Vec<i16>> {
        let stride = checked_span(&[self.width, self.components], "lossless encode row")?;
        try_filled_vec(stride, 0i16, "lossless encode differences")
    }

    pub(crate) fn optimized<T: Copy + Into<i32>>(&self, pixels: &[T]) -> Result<Vec<u8>> {
        let mut scratch = self.scratch()?;
        let mut histogram = [0u64; 17];
        let rows = pixels.chunks_exact(scratch.len());
        self.rows(rows.clone(), &mut scratch, |row, _| {
            for &diff in row {
                histogram[category(diff)] += 1;
            }
        });
        let (bits, values) = huff_opt::gen_lossless_table(&histogram);
        let table = build_huff_table(&bits, &values);
        // Counts include restart-boundary predictions. Budget three bytes
        // per restart (alignment and marker) and 1/16 extra for stuffing.
        // The entropy writer grows if the estimate is exceeded.
        let entropy_bits: u64 = histogram
            .iter()
            .enumerate()
            .map(|(i, &n)| n * u64::from(Code::new(&table, i).len))
            .sum();
        let bytes = entropy_bits.div_ceil(8);
        let restarts = (self.width as u64 * self.height as u64 - 1)
            .checked_div(u64::from(self.restart_interval))
            .unwrap_or(0);
        let mut output = output_buffer(bytes + bytes / 16 + 3 * restarts)?;
        marker_writer::write_soi(&mut output);
        let (frame, scan) = if self.components == 1 {
            marker_writer::write_app0_jfif(&mut output);
            (&[(1, 1, 1, 0)][..], &[(1, 0)][..])
        } else {
            // Lossless RGB is coded directly in RGB channel order.
            marker_writer::write_app14_adobe(&mut output, 0);
            (
                &[(b'R', 1, 1, 0), (b'G', 1, 1, 0), (b'B', 1, 1, 0)][..],
                &[(b'R', 0), (b'G', 0), (b'B', 0)][..],
            )
        };
        marker_writer::write_sof3(
            &mut output,
            self.width as u16,
            self.height as u16,
            self.precision,
            frame,
        );
        marker_writer::write_dht(&mut output, 0, 0, &bits, &values);
        if self.restart_interval != 0 {
            marker_writer::write_dri(&mut output, self.restart_interval);
        }
        marker_writer::write_sos_lossless(&mut output, scan, self.predictor, self.point_transform);
        Ok(self.huffman(rows, &mut scratch, &table, output))
    }

    pub(crate) fn fixed<'a>(
        &self,
        rows: impl ExactSizeIterator<Item = &'a [u16]>,
    ) -> Result<Vec<u8>> {
        let mut scratch = self.scratch()?;
        // The fixed table uses up to 28 bits per signed difference.
        let mut output = output_buffer(scratch.len() as u64 * self.height as u64 * 4)?;
        marker_writer::write_soi(&mut output);
        marker_writer::write_dht(&mut output, 0, 0, &EXT_BITS, &EXT_VALUES);
        if self.components == 3 {
            marker_writer::write_dht(&mut output, 0, 1, &EXT_BITS, &EXT_VALUES);
        }
        let frame = [(1, 1, 1, 0), (2, 1, 1, 0), (3, 1, 1, 0)];
        let scan = [(1, 0), (2, 1), (3, 1)];
        marker_writer::write_sof3(
            &mut output,
            self.width as u16,
            self.height as u16,
            self.precision,
            &frame[..self.components],
        );
        marker_writer::write_sos_lossless(
            &mut output,
            &scan[..self.components],
            self.predictor,
            self.point_transform,
        );
        let table = build_huff_table(&EXT_BITS, &EXT_VALUES);
        Ok(self.huffman(rows, &mut scratch, &table, output))
    }

    fn huffman<'a, T: Copy + Into<i32> + 'a>(
        &self,
        rows: impl ExactSizeIterator<Item = &'a [T]>,
        scratch: &mut [i16],
        table: &HuffTable,
        output: Vec<u8>,
    ) -> Vec<u8> {
        let codes: [Code; 17] = core::array::from_fn(|i| Code::new(table, i));
        let mut writer = BitWriter::from_prefix(output);
        let mut index = 0;
        self.rows(rows, scratch, |row, restart| {
            if restart {
                writer.flush();
                writer.write_restart_marker(index);
                index = (index + 1) & 7;
            }
            for &diff in row {
                let code = codes[category(diff)];
                let magnitude = (diff.wrapping_add(diff >> 15) as u16) & code.mask;
                writer.put_bits(code.prefix | u32::from(magnitude), code.len);
            }
        });
        finish_output(writer.into_vec())
    }

    pub(crate) fn arithmetic(&self, pixels: &[u8]) -> Result<Vec<u8>> {
        let mut scratch = self.scratch()?;
        let mut output = output_buffer(pixels.len() as u64)?;
        marker_writer::write_soi(&mut output);
        let frame = [(1, 1, 1, 0), (2, 1, 1, 0), (3, 1, 1, 0)];
        let scan = [(1, 0), (2, 0), (3, 0)];
        marker_writer::write_sof11(
            &mut output,
            self.width as u16,
            self.height as u16,
            self.precision,
            &frame[..self.components],
        );
        marker_writer::write_dac(&mut output, 1, &[(0, 1), (0, 1)], 0, &[5, 5]);
        marker_writer::write_sos_lossless(
            &mut output,
            &scan[..self.components],
            self.predictor,
            self.point_transform,
        );

        let mut encoder = ArithEncoder::from_prefix(output);
        let rows = pixels.chunks_exact(scratch.len());
        self.rows(rows, &mut scratch, |row, _| {
            if self.components == 1 {
                for &diff in row {
                    encoder.encode_dc_difference(i32::from(diff), 0, 0);
                }
            } else {
                for rgb in row.chunks_exact(3) {
                    for (c, &diff) in rgb.iter().enumerate() {
                        encoder.encode_dc_difference(i32::from(diff), c, 0);
                    }
                }
            }
        });
        Ok(finish_output(encoder.into_vec()))
    }
}

/// Fixed and arithmetic coding do not have a first-pass size estimate.
/// Release oversized reservations on low-entropy images, avoiding another
/// allocator call for small buffers or a close estimate.
fn finish_output(mut output: Vec<u8>) -> Vec<u8> {
    marker_writer::write_eoi(&mut output);
    let spare = output.capacity() - output.len();
    if spare > output.len() && spare > 64 * 1024 {
        // Vec::shrink_to_fit can abort if the allocator refuses. The
        // original allocation already contains a complete JPEG.
        if let Ok(trimmed) =
            crate::common::try_alloc::try_copy_of(&output, "lossless compact output")
        {
            return trimmed;
        }
    }
    output
}

/// All estimates are bounded by a 65535 x 65535 frame of three channels,
/// at most 31 bits per symbol plus stuffing and restart markers. Compute
/// in u64 before narrowing on 32-bit targets. Include headers and EOI.
fn output_buffer(entropy: u64) -> Result<Vec<u8>> {
    let requested = entropy + 512;
    let bytes = usize::try_from(requested).map_err(|_| JpegError::LimitExceeded {
        what: "lossless encode output",
        actual: requested,
        limit: isize::MAX as u64,
    })?;
    try_reserved_vec(bytes, "lossless encode output")
}

fn category(diff: i16) -> usize {
    (16 - diff.unsigned_abs().leading_zeros()) as usize
}

/// Huffman prefix and magnitude in a single BitWriter call. Category 16
/// denotes the unique value -32768 and has no magnitude bits (T.81 H.1.2.2).
#[derive(Clone, Copy)]
struct Code {
    prefix: u32,
    mask: u16,
    len: u8,
}

impl Code {
    fn new(table: &HuffTable, index: usize) -> Self {
        let extra = if index == 16 { 0 } else { index as u8 };
        Self {
            prefix: u32::from(table.ehufco[index]) << extra,
            mask: (1u16 << extra) - 1,
            len: table.ehufsi[index] + extra,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_diff_16_matches_c_int16_storage() {
        // Keeping +4000 for P=12 and +15 for P=4 matters even though their
        // precision-folded versions reconstruct to the same pixel values.
        for (precision, left, current, expected) in [
            (16, 0u16, 65535u16, -1),
            (12, 0, 4000, 4000),
            (4, 0, 15, 15),
            (16, 32768, 0, i16::MIN),
        ] {
            let scan = LosslessScan {
                width: 2,
                height: 1,
                components: 1,
                precision,
                predictor: 1,
                point_transform: 0,
                restart_interval: 0,
            };
            let mut row = [0; 2];
            scan.differences(&[left, current], None, &mut row);
            assert_eq!(row[1], expected);
        }
    }

    #[test]
    fn largest_rgb_histogram_keeps_rare_categories() {
        let mut counts = [0; 17];
        counts[0] = 3u64 * 65535 * 65535 - 1;
        counts[16] = 1;
        let (bits, values) = huff_opt::gen_lossless_table(&counts);
        let table = build_huff_table(&bits, &values);
        assert!(table.ehufsi[0] > 0);
        assert!(table.ehufsi[16] > 0);
        assert_eq!(Code::new(&table, 16).len, table.ehufsi[16]);
    }

    #[test]
    fn large_histogram_keeps_the_original_frequency_order() {
        // A 40000 x 25000 grayscale scan can yield this histogram.
        let mut freq = [0u64; 17];
        freq[..3].copy_from_slice(&[999_999_997, 1, 2]);
        let (bits, values) = huff_opt::gen_lossless_table(&freq);
        assert_eq!(&bits[1..=3], &[1, 1, 1]);
        assert_eq!(values, [0, 2, 1]);
    }
}

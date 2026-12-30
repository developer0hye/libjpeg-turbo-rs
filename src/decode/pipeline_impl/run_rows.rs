//! The part of a row of MCUs that [`McuRuns`] can read.
//!
//! The row loops of `raw_strips.rs` and `baseline.rs` decode one block after
//! the other and handle everything that a stream can hold. Before they begin
//! with a row, a [`RowRun`] takes as many of its MCUs as are nothing out of the
//! ordinary, usually all of them; the loop goes on with the next one. Reader, DC
//! predictors and the count of MCUs stand then where the loop itself would have
//! left them.

use super::color::IdctLayout;
use super::Decoder;
use crate::common::error::Result;
use crate::common::huffman_table::HuffmanTable;
use crate::common::try_alloc::try_with_capacity;
use crate::common::types::MAX_COMPONENTS;
use crate::decode::bitstream::BitReader;
use crate::decode::entropy::McuDecoder;
use crate::decode::mcu_runs::{Decoded, McuRuns, RunBlock, TakeDecoded, MOST_BLOCKS};
use crate::decode::pair_tables::PairTables;
use crate::simd::{run_bit_work, BitWork};
use alloc::vec::Vec;

/// The entropy decoder of the runs is made for 64-bit registers.
const IS_USED: bool = cfg!(any(target_pointer_width = "64", target_family = "wasm"));

/// The least entropy-coded bytes for which runs are used, if tables of the
/// file's own have to be made for them, and if all tables are those of Annex K,
/// which are made once per process. Smaller files gained little or lost
/// (pictures of 16 to 256 pixels at three qualities: all gained from 3,045 and
/// from 457 bytes on with an i5-10400, from 2,382 and from 236 with an Apple M2).
const LEAST_BYTES: [usize; 2] = [3072, 384];

/// The least blocks in a row of MCUs for which runs are used. A run costs
/// something before its first MCU: strips of up to six blocks a row could be
/// slower by 22%, strips of 8 or more by 0.6% (gray, 4:2:0 and 4:4:4, flat
/// pictures and photographs of 8 to 128 pixels width, i5-10400).
const LEAST_BLOCKS_IN_ROW: usize = 8;

#[cfg(all(any(test, fuzzing), feature = "std"))]
std::thread_local! {
    /// In place of [`LEAST_BYTES`], and how many MCUs came from runs.
    static IN_TEST: core::cell::Cell<([usize; 2], usize)> = const {
        core::cell::Cell::new((if cfg!(fuzzing) { [0; 2] } else { LEAST_BYTES }, 0))
    };
}

/// Calls `decode`, for which runs are used from `least` bytes on. Returns also
/// how many MCUs came from them.
#[cfg(all(any(test, fuzzing), feature = "std"))]
pub(crate) fn with_runs_from<T>(least: usize, decode: impl FnOnce() -> T) -> (T, usize) {
    let before: ([usize; 2], usize) = IN_TEST.replace(([least; 2], 0));
    let result: T = decode();
    let (_, mcus) = IN_TEST.replace(before);
    (result, mcus)
}

/// The pair tables of one component.
#[derive(Clone, Copy)]
enum Tables {
    AnnexK(&'static PairTables),
    /// Its place in [`ScanRuns::own`]
    Own(usize),
}

/// The DC and AC table of a component, if there is one.
type Pair<'t> = Option<(&'t HuffmanTable, &'t HuffmanTable)>;

/// What the runs of one scan need, all allocated once.
pub(crate) struct ScanRuns {
    runs: McuRuns,
    own: Vec<PairTables>,
    of_component: [Option<Tables>; MAX_COMPONENTS],
}

/// What a row needs to know about one component of its scan.
#[derive(Clone, Copy)]
pub(super) struct RunComponent<'t> {
    pub(super) horizontal: usize,
    pub(super) vertical: usize,
    pub(super) dc_predictor: usize,
    pub(super) quant: &'t [u16; 64],
    pub(super) idct: IdctLayout,
}

/// One block of an MCU: where its samples go and how they are made.
#[derive(Clone, Copy)]
struct PlacedBlock<'t> {
    plane: usize,
    /// Offset in the plane for the first MCU of the row, and from one MCU to
    /// the next
    first: usize,
    step: usize,
    /// It is the first one of its row of blocks in the MCU.
    is_leftmost: bool,
    dc_predictor: usize,
    quant: &'t [u16; 64],
    idct: IdctLayout,
}

/// Where the entropy decoder stands in the scan.
pub(super) struct ScanCursor<'r, 'a> {
    pub(super) reader: &'r mut BitReader<'a>,
    pub(super) mcu_decoder: &'r mut McuDecoder,
    /// MCUs decoded so far, all rows together
    pub(super) mcu_count: &'r mut u32,
    pub(super) restart_interval: u32,
}

/// A row of MCUs whose first part a run may decode.
pub(super) struct RowRun<'s, 'd, 'r, 'a, 't> {
    pub(super) decoder: &'s Decoder<'d>,
    pub(super) scan: &'s mut ScanRuns,
    pub(super) cursor: ScanCursor<'r, 'a>,
    pub(super) mcus: usize,
    /// Which row of MCUs of the planes it is
    pub(super) mcu_y: usize,
    /// Those of the scan, in its order
    pub(super) components: &'s [RunComponent<'t>],
}

impl RowRun<'_, '_, '_, '_, '_> {
    /// Decodes MCUs from the start of the row on as long as they are nothing
    /// out of the ordinary, and writes their samples into `planes`, which come
    /// in the order of the components. Without planes nothing is transformed.
    /// Returns how many MCUs: the caller goes on with the next one, if there is
    /// one.
    pub(super) fn decode<'p>(self, planes: impl Iterator<Item = &'p mut [u8]>) -> Result<usize> {
        let mut slices: [&mut [u8]; MAX_COMPONENTS] = Default::default();
        let mut count: usize = 0;
        for (slice, plane) in slices.iter_mut().zip(planes) {
            *slice = plane;
            count += 1;
        }
        self.decode_into(&mut slices[..count])
    }

    /// Apart from `decode`, so that it is compiled once for all kinds of planes.
    #[inline(never)]
    fn decode_into(self, planes: &mut [&mut [u8]]) -> Result<usize> {
        run_bit_work((self, planes))
    }
}

impl BitWork for (RowRun<'_, '_, '_, '_, '_>, &mut [&mut [u8]]) {
    type Output = Result<usize>;

    #[inline(always)]
    fn run(self) -> Result<usize> {
        let (row, planes) = self;
        let RowRun {
            decoder,
            scan,
            cursor,
            mcus,
            mcu_y,
            components,
        } = row;
        let ScanCursor {
            reader,
            mcu_decoder,
            mcu_count,
            restart_interval,
        } = cursor;
        let ScanRuns {
            runs,
            own,
            of_component,
        } = scan;
        let tables_of = |index: usize| -> Option<&PairTables> {
            match of_component.get(index)?.as_ref()? {
                Tables::AnnexK(tables) => Some(tables),
                Tables::Own(index) => own.get(*index),
            }
        };
        let (Some(first), Some(tables)) = (components.first(), tables_of(0)) else {
            return Ok(0);
        };
        // The blocks of an MCU, in the order of the scan
        let mut coded: [RunBlock<'_>; MOST_BLOCKS] = [RunBlock {
            tables,
            component: first.dc_predictor,
        }; MOST_BLOCKS];
        let mut placed: [PlacedBlock<'_>; MOST_BLOCKS] = [PlacedBlock {
            plane: 0,
            first: 0,
            step: 0,
            is_leftmost: true,
            dc_predictor: first.dc_predictor,
            quant: first.quant,
            idct: first.idct,
        }; MOST_BLOCKS];
        let mut count: usize = 0;
        for (plane, component) in components.iter().enumerate() {
            let Some(tables) = tables_of(plane) else {
                return Ok(0);
            };
            for v in 0..component.vertical {
                for h in 0..component.horizontal {
                    let (Some(coded), Some(placed)) = (coded.get_mut(count), placed.get_mut(count))
                    else {
                        return Ok(0);
                    };
                    *coded = RunBlock {
                        tables,
                        component: component.dc_predictor,
                    };
                    *placed = PlacedBlock {
                        plane,
                        first: component.idct.offset(h, mcu_y * component.vertical + v),
                        step: component.idct.offset(component.horizontal, 0),
                        is_leftmost: h == 0,
                        dc_predictor: component.dc_predictor,
                        quant: component.quant,
                        idct: component.idct,
                    };
                    count += 1;
                }
            }
        }
        let coded: &[RunBlock<'_>] = &coded[..count];
        // Without planes nothing is transformed.
        let count: usize = if planes.is_empty() { 0 } else { count };
        let placed: &[PlacedBlock<'_>] = &placed[..count];

        let mut done: usize = 0;
        while done < mcus {
            let mut most: usize = mcus - done;
            let mut before = None;
            if restart_interval > 0 {
                let position: u32 = *mcu_count % restart_interval;
                if position == 0 && *mcu_count > 0 {
                    before = Some(reader.state());
                    reader.reset();
                    mcu_decoder.reset();
                }
                most = most.min((restart_interval - position) as usize);
            }
            let mut sink = RowSink {
                decoder,
                placed,
                first_mcu: done,
                planes: &mut *planes,
            };
            let count: usize =
                runs.run(reader, mcu_decoder.predictors(), coded, most, &mut sink)?;
            if count == 0 {
                if let Some(state) = before {
                    // The caller's loop begins the interval itself.
                    *reader = BitReader::resume_windowed(reader.data(), state, true);
                }
            }
            done += count;
            *mcu_count += count as u32;
            if count < most {
                break;
            }
        }
        #[cfg(all(any(test, fuzzing), feature = "std"))]
        IN_TEST.with(|cell| cell.set((cell.get().0, cell.get().1 + done)));
        Ok(done)
    }
}

/// Makes the samples of a run's MCUs.
struct RowSink<'s, 'd, 't, 'p> {
    decoder: &'s Decoder<'d>,
    placed: &'s [PlacedBlock<'t>],
    /// Where the run begins in the row
    first_mcu: usize,
    planes: &'s mut [&'p mut [u8]],
}

impl TakeDecoded for RowSink<'_, '_, '_, '_> {
    #[inline(always)]
    fn take(&mut self, first: usize, decoded: Decoded<'_>) -> Result<()> {
        let (decoder, placed) = (self.decoder, self.placed);
        let mcu_x: usize = self.first_mcu + first;
        let (blocks, lasts) = match decoded {
            Decoded::Mcu(blocks, lasts) => (blocks, lasts),
            Decoded::Repeated(count, values) => {
                return decoder.place_repeated(placed, mcu_x, count, values, self.planes);
            }
        };
        for ((block, coeffs), &last) in placed.iter().zip(blocks).zip(lasts) {
            let offset: usize = block.first + mcu_x * block.step;
            let (quant, idct) = (block.quant, &block.idct);
            let plane: &mut [u8] = self.planes[block.plane];
            if last == 0 {
                decoder.idct_dc_with_layout(coeffs[0], quant, plane, offset, idct)?;
            } else {
                decoder.idct_block_with_layout(coeffs, quant, plane, offset, idct, false)?;
            }
        }
        Ok(())
    }
}

impl ScanRuns {
    fn new(components: &[Pair<'_>; MAX_COMPONENTS], may_make: bool) -> Option<Vec<Self>> {
        // Components often share their tables.
        let mut pairs: [Pair<'_>; MAX_COMPONENTS] = [None; MAX_COMPONENTS];
        let mut count: usize = 0;
        let mut of_component: [Option<Tables>; MAX_COMPONENTS] = [None; MAX_COMPONENTS];
        for (slot, &(dc, ac)) in of_component.iter_mut().zip(components.iter().flatten()) {
            if let Some(tables) = PairTables::of_annex_k(dc, ac) {
                *slot = Some(Tables::AnnexK(tables));
                continue;
            }
            if !may_make {
                return None;
            }
            let is_same = |pair: &Pair<'_>| {
                pair.is_some_and(|pair| core::ptr::eq(pair.0, dc) && core::ptr::eq(pair.1, ac))
            };
            let index: usize = pairs.iter().position(is_same).unwrap_or(count);
            if index == count {
                pairs[count] = Some((dc, ac));
                count += 1;
            }
            *slot = Some(Tables::Own(index));
        }
        let mut own: Vec<PairTables> = try_with_capacity(count, "entropy tables").ok()?;
        for (dc, ac) in pairs.into_iter().flatten() {
            if !PairTables::add_to(&mut own, dc, ac) {
                return None;
            }
        }
        let mut scan: Vec<Self> = try_with_capacity(1, "entropy runs").ok()?;
        scan.push(Self {
            runs: McuRuns::new(),
            own,
            of_component,
        });
        Some(scan)
    }
}

impl Decoder<'_> {
    /// The runs of a scan of `bytes` bytes, whose components are coded by the
    /// DC and AC tables in `components`.
    ///
    /// `None` where they do not pay or cannot be: a small scan or a narrow one, a
    /// resync strategy (it looks at what stands in front of a restart marker),
    /// tables that no encoder makes, MCUs of more blocks than the standard
    /// allows, or no memory. (In a `Vec`, for a fallible allocation.)
    pub(super) fn scan_runs<'t>(
        &self,
        components: impl Iterator<Item = (&'t HuffmanTable, &'t HuffmanTable)>,
        blocks_per_mcu: usize,
        mcus_per_row: usize,
        bytes: usize,
    ) -> Option<Vec<ScanRuns>> {
        let is_possible: bool = IS_USED
            && (1..=MOST_BLOCKS).contains(&blocks_per_mcu)
            && self.resync_strategy.borrow().is_none();
        #[cfg(not(all(any(test, fuzzing), feature = "std")))]
        let least: [usize; 2] = LEAST_BYTES;
        #[cfg(all(any(test, fuzzing), feature = "std"))]
        let (least, _) = IN_TEST.get();
        let is_narrow: bool = mcus_per_row * blocks_per_mcu < LEAST_BLOCKS_IN_ROW;
        // (Tests and fuzz targets use runs everywhere.)
        if !is_possible || bytes < least[1] || is_narrow && least[1] > 0 {
            return None;
        }
        let mut tables: [Pair<'_>; MAX_COMPONENTS] = [None; MAX_COMPONENTS];
        for (slot, pair) in tables.iter_mut().zip(components) {
            *slot = Some(pair);
        }
        ScanRuns::new(&tables, bytes >= least[0])
    }

    /// Writes the samples of `count` MCUs from the one at `mcu_x` on, whose
    /// blocks have only the DC value of their component in `values`.
    #[inline(never)]
    fn place_repeated(
        &self,
        placed: &[PlacedBlock<'_>],
        mcu_x: usize,
        count: usize,
        values: &[i16; 4],
        planes: &mut [&mut [u8]],
    ) -> Result<()> {
        for block in placed.iter().filter(|block| block.is_leftmost) {
            let begin: usize = block.first + mcu_x * block.step;
            self.idct_repeated_dc(
                values[block.dc_predictor & 3],
                block.quant,
                planes[block.plane],
                begin..begin + count * block.step,
                &block.idct,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    use super::*;
    use crate::api::coefficient::{read_coefficients, write_coefficients};
    use crate::api::encoder::Encoder;
    use crate::common::types::{DctMethod, PixelFormat, ScalingFactor, Subsampling};
    use crate::decode::random_scan_tests::{damage, Random};
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;
    use core::mem::size_of;

    /// `docs/STABILITY.md` tells users how much memory runs take at most.
    #[test]
    fn working_memory_is_as_documented() {
        let most: usize = size_of::<ScanRuns>() + 4 * size_of::<PairTables>();
        assert!(most <= 90 * 1024, "{most} bytes");
    }

    /// Strips of fewer than eight blocks a row are left to the loops, whatever
    /// their length.
    #[test]
    fn narrow_scans_have_no_runs() {
        use Subsampling::{S420, S444};
        for (format, sampling, width, is_narrow) in [
            (PixelFormat::Grayscale, S444, 56, true),
            (PixelFormat::Grayscale, S444, 64, false),
            (PixelFormat::Rgb, S444, 16, true),
            (PixelFormat::Rgb, S444, 24, false),
            (PixelFormat::Rgb, S420, 16, true),
            (PixelFormat::Rgb, S420, 32, false),
        ] {
            let height: usize = if cfg!(miri) { 16 } else { 64 };
            let size: usize = width * height * format.bytes_per_pixel();
            let pixels: Vec<u8> = (0..size).map(|i| ((i * i) >> 7) as u8).collect();
            let jpeg: Vec<u8> = Encoder::new(&pixels, width, height, format)
                .subsampling(sampling)
                .encode()
                .unwrap();
            let decode = || Decoder::new(&jpeg).unwrap().decode_image().unwrap().data;
            let (by_loops, none) = with_runs_from(usize::MAX, decode);
            let (found, mcus) = with_runs_from(1, decode);
            let what = format!("{width} pixels, {format:?}, {sampling:?}: {mcus} MCUs");
            assert_eq!(none, 0, "{what}");
            assert_eq!(mcus == 0, is_narrow || !IS_USED, "{what}");
            assert!(found == by_loops, "{what}");
        }
    }

    /// Tables are made for a scan of some size, and not for a small one in front
    /// of it: a file can have thousands of small scans.
    #[test]
    fn small_scans_of_a_large_file_have_no_runs() {
        let mut random = Random(9);
        // Two components of one colour, and one of noise
        let grays: [Vec<u8>; 3] = [0, 0, 255].map(|noise: u8| {
            let pixels: Vec<u8> = (0..64 * 16).map(|_| random.next() as u8 & noise).collect();
            Encoder::new(&pixels, 64, 16, PixelFormat::Grayscale)
                .encode()
                .unwrap()
        });
        let jpeg: Vec<u8> = separate_scans(&grays, 64, 16, 1, 1);
        assert!(jpeg.len() > 2 * LEAST_BYTES[1], "{} bytes", jpeg.len());
        let decode = || Decoder::new(&jpeg).unwrap().decode_image().unwrap().data;
        let (by_loops, _) = with_runs_from(usize::MAX, decode);
        let (found, mcus) = with_runs_from(LEAST_BYTES[1], decode);
        let of_the_last_scan: usize = if IS_USED { 16 } else { 0 };
        assert_eq!(mcus, of_the_last_scan);
        assert!(found == by_loops);
    }

    /// A sound file is read by runs from its first MCU to its last: also where
    /// an MCU goes on behind the end of the window, and what is left there from
    /// before looks unusual.
    #[test]
    fn sound_files_are_read_by_runs_alone() {
        let mut random = Random(6);
        let (width, height): (usize, usize) = if cfg!(miri) { (64, 64) } else { (640, 480) };
        let jpeg: Vec<u8> = Encoder::new(
            &vec![0; width * height],
            width,
            height,
            PixelFormat::Grayscale,
        )
        .encode()
        .unwrap();
        // Blocks of about 200 bytes: a run keeps 128 ready for each.
        let mut coefficients = read_coefficients(&jpeg).unwrap();
        for block in &mut coefficients.components[0].blocks {
            for value in &mut block[1..] {
                *value = (512 + random.below(512) as i16) * [1, -1][random.below(2)];
            }
        }
        let jpeg: Vec<u8> = write_coefficients(&coefficients).unwrap();
        assert!(jpeg.len() > 190 * width * height / 64);
        let decode = || Decoder::new(&jpeg).unwrap().decode_image().unwrap().data;
        let (_, mcus) = with_runs_from(0, decode);
        assert_eq!(mcus, if IS_USED { width * height / 64 } else { 0 });
    }

    /// Components share the tables of one pair, but only of the same pair.
    #[test]
    fn each_pair_of_tables_is_made_once() {
        let table = |symbols: &[u8]| {
            let mut counts = [0u8; 17];
            counts[4] = symbols.len() as u8;
            HuffmanTable::build(&counts, symbols).unwrap()
        };
        let (dc, ac, other) = (table(&[0, 1, 2]), table(&[0, 1, 2, 3]), table(&[0, 4]));
        let [annex_dc, _, annex_ac, _] = crate::common::huffman_table::std_huffman_tables();
        let scan = |pairs: &[(&HuffmanTable, &HuffmanTable)], may_make| {
            let tables: [Pair<'_>; 4] = core::array::from_fn(|index| pairs.get(index).copied());
            let mut runs = ScanRuns::new(&tables, may_make)?;
            let ScanRuns {
                own, of_component, ..
            } = runs.pop()?;
            let of_component = of_component.map(|tables| match tables {
                Some(Tables::AnnexK(_)) => 'k',
                Some(Tables::Own(index)) => char::from(b'0' + index as u8),
                None => '-',
            });
            Some((own.len(), String::from_iter(of_component)))
        };
        let annex_k = (annex_dc.as_ref(), annex_ac.as_ref());
        let found = scan(&[(&dc, &ac), (&dc, &other), annex_k, (&dc, &ac)], true);
        assert_eq!(found, Some((2, "01k0".into())));
        assert_eq!(scan(&[annex_k; 2], false), Some((0, "kk--".into())));
        assert_eq!(scan(&[annex_k, (&dc, &ac)], false), None);
    }

    /// Areas of one colour, of a pattern that repeats itself, of a slope and of
    /// noise, whose borders are anywhere.
    fn picture(random: &mut Random, width: usize, height: usize, channels: usize) -> Vec<u8> {
        let mut pixels: Vec<u8> = vec![200; width * height * channels];
        for _ in 0..1 + random.below(8) {
            let (left, top) = (random.below(width), random.below(height));
            let right: usize = left + 1 + random.below(width - left);
            let bottom: usize = top + 1 + random.below(height - top);
            let kind: usize = random.below(5);
            let colour: u64 = random.next();
            let cell: usize = 1 + random.below(12);
            for y in top..bottom {
                for x in left..right {
                    for channel in 0..channels {
                        let base: u8 = (colour >> (8 * channel)) as u8;
                        pixels[(y * width + x) * channels + channel] = match kind {
                            0 => base,
                            1 if (x / cell + y / cell).is_multiple_of(2) => base,
                            1 => !base,
                            2 => (x * cell / 4 + y).min(255) as u8,
                            3 => random.next() as u8,
                            _ => base ^ (random.next() & 15) as u8,
                        };
                    }
                }
            }
        }
        pixels
    }

    /// The marker segments of a file up to its scan: marker, and place of the
    /// bytes from the marker on. The last one is the scan's.
    fn segments(jpeg: &[u8]) -> Vec<(u8, core::ops::Range<usize>)> {
        let mut found: Vec<(u8, core::ops::Range<usize>)> = Vec::new();
        let mut at: usize = 2;
        while found.last().is_none_or(|segment| segment.0 != 0xDA) {
            let length: usize = usize::from(jpeg[at + 2]) << 8 | usize::from(jpeg[at + 3]);
            found.push((jpeg[at + 1], at..at + 2 + length));
            at += 2 + length;
        }
        found
    }

    /// One file of three gray ones, with a scan for each component. The chroma
    /// has `1 / h` of the width and `1 / v` of the height.
    fn separate_scans(grays: &[Vec<u8>; 3], width: usize, height: usize, h: u8, v: u8) -> Vec<u8> {
        let mut jpeg: Vec<u8> = vec![0xFF, 0xD8];
        for (id, gray) in (1u8..).zip(grays) {
            let segments = segments(gray);
            for (marker, range) in &segments {
                // Quantization tables and the interval once, codes for each scan
                if *marker == 0xC4 || (id == 1 && matches!(*marker, 0xDB | 0xDD)) {
                    jpeg.extend(&gray[range.clone()]);
                }
            }
            if id == 1 {
                jpeg.extend([0xFF, 0xC0, 0, 17, 8]);
                jpeg.extend((height as u16).to_be_bytes());
                jpeg.extend((width as u16).to_be_bytes());
                jpeg.extend([3, 1, h << 4 | v, 0, 2, 0x11, 0, 3, 0x11, 0]);
            }
            jpeg.extend([0xFF, 0xDA, 0, 8, 1, id, 0, 0, 63, 0]);
            jpeg.extend(&gray[segments.last().unwrap().1.end..gray.len() - 2]);
        }
        jpeg.extend([0xFF, 0xD9]);
        jpeg
    }

    fn random_scans(random: &mut Random, width: usize, height: usize, h: u8, v: u8) -> Vec<u8> {
        let (quality, is_optimized) = ([30, 75, 95][random.below(3)], random.one_in(2));
        let restart: u16 = [0, 0, 1, 7, 50][random.below(5)];
        let (narrow, low) = (width.div_ceil(h.into()), height.div_ceil(v.into()));
        let grays = [(width, height), (narrow, low), (narrow, low)].map(|(width, height)| {
            let pixels: Vec<u8> = picture(random, width, height, 1);
            Encoder::new(&pixels, width, height, PixelFormat::Grayscale)
                .quality(quality)
                .optimize_huffman(is_optimized)
                .restart_blocks(restart)
                .encode()
                .unwrap()
        });
        separate_scans(&grays, width, height, h, v)
    }

    #[derive(Debug, Clone, Copy)]
    struct Settings {
        is_lenient: bool,
        scale: ScalingFactor,
        format: Option<PixelFormat>,
        crop: Option<(usize, usize, usize, usize)>,
        method: DctMethod,
        is_fast_upsample: bool,
    }

    impl Settings {
        fn random(random: &mut Random, width: usize, height: usize, is_gray: bool) -> Self {
            let scale: ScalingFactor = if random.one_in(2) {
                ScalingFactor::SUPPORTED[random.below(16)]
            } else {
                ScalingFactor::default()
            };
            let crop = random.one_in(4).then(|| {
                let (width, height) = (scale.scale_dim(width), scale.scale_dim(height));
                let (x, y) = (random.below(width), random.below(height));
                (
                    x,
                    y,
                    1 + random.below(width - x),
                    1 + random.below(height - y),
                )
            });
            Self {
                is_lenient: random.one_in(2),
                scale,
                format: (!is_gray).then(|| {
                    [PixelFormat::Rgb, PixelFormat::Bgra, PixelFormat::Grayscale][random.below(3)]
                }),
                crop,
                method: match random.below(8) {
                    0 => DctMethod::IsFast,
                    1 => DctMethod::Float,
                    _ => DctMethod::IsLow,
                },
                is_fast_upsample: random.one_in(4),
            }
        }

        fn decoder<'j>(&self, jpeg: &'j [u8]) -> Result<Decoder<'j>> {
            let mut decoder: Decoder<'j> = Decoder::new(jpeg)?;
            decoder.set_lenient(self.is_lenient);
            decoder.set_scale(self.scale);
            decoder.set_dct_method(self.method);
            decoder.set_fast_upsample(self.is_fast_upsample);
            if let Some(format) = self.format {
                decoder.set_output_format(format);
            }
            if let Some((x, y, width, height)) = self.crop {
                decoder.set_crop_region(x, y, width, height);
            }
            Ok(decoder)
        }

        /// All that a caller sees of a decode into pixels, into planes, into
        /// strips of planes and into rows, also after an error.
        fn decode(&self, jpeg: &[u8]) -> [(String, Vec<u8>); 4] {
            let mut pixels: Vec<u8> = Vec::new();
            let image: Result<_> = self.decoder(jpeg).and_then(|decoder| {
                pixels = vec![0xA5; decoder.output_buffer_size()?];
                let info = decoder.decode_image_into(&mut pixels)?;
                Ok((info.width, info.height, info.warnings))
            });
            let mut planes: Vec<u8> = Vec::new();
            let raw: Result<_> = self.decoder(jpeg).and_then(|decoder| {
                planes = decoder.decode_raw()?.planes.concat();
                Ok(())
            });
            let mut strips: Vec<u8> = Vec::new();
            let mut read_strips = || -> Result<()> {
                let mut decoder: Decoder<'_> = Decoder::new(jpeg)?;
                decoder.set_lenient(self.is_lenient);
                let mut reader = decoder.into_raw_strips()?;
                while let Some(strip) = reader.next_strip()? {
                    for plane in strip.planes() {
                        strips.extend(plane.padded_data());
                    }
                }
                Ok(())
            };
            let strip: Result<()> = read_strips();
            let mut rows: Vec<u8> = Vec::new();
            let row: Result<_> = crate::for_each_rgb_row(jpeg, |row| {
                rows.extend(row);
                Ok(())
            });
            [
                (format!("{image:?}"), pixels),
                (format!("{raw:?}"), planes),
                (format!("{strip:?}"), strips),
                (format!("{:?}", row.map(drop)), rows),
            ]
        }
    }

    /// A narrow gray picture is decoded several strips at a time, by the reader
    /// of strips one by one. Whatever the file is, both give the same.
    #[test]
    fn several_gray_strips_decode_as_one_by_one() {
        let mut random = Random(12);
        let [count, widest, highest, states]: [usize; 4] = if cfg!(miri) {
            [1, 8, 40, 2]
        } else {
            [400, 140, 700, 4]
        };
        let mut alike: [usize; 2] = [0; 2];
        for i in 0..count {
            let (width, height) = (1 + random.below(widest), 1 + random.below(highest));
            let (h, v) = [(1, 1), (1, 1), (2, 2), (1, 2)][random.below(4)];
            let pixels: Vec<u8> = picture(&mut random, width, height, 1);
            let mut jpeg: Vec<u8> = Encoder::new(&pixels, width, height, PixelFormat::Grayscale)
                .quality([20, 75, 90, 100][random.below(4)])
                .sampling_factors(vec![(h, v)])
                .optimize_huffman(random.one_in(2))
                .restart_blocks([0, 0, 0, 1, 5, 40][random.below(6)])
                .encode()
                .unwrap();
            let begin: usize = segments(&jpeg).last().unwrap().1.end;
            for damages in 0..states {
                let how: &str = if damages > 0 {
                    damage(&mut random, &mut jpeg, begin)
                } else {
                    "sound"
                };
                for is_lenient in [false, true] {
                    let decoder = || -> Result<Decoder<'_>> {
                        let mut decoder: Decoder<'_> = Decoder::new(&jpeg)?;
                        decoder.set_lenient(is_lenient);
                        Ok(decoder)
                    };
                    let mut rows: Vec<u8> = Vec::new();
                    let read = decoder()
                        .and_then(Decoder::into_raw_strips)
                        .and_then(|reader| {
                            reader.for_each_strip(|strip| {
                                strip.planes().for_each(|plane| {
                                    plane.rows().for_each(|row| rows.extend(row));
                                });
                                Ok(())
                            })
                        });
                    for format in [PixelFormat::Grayscale, PixelFormat::Rgb] {
                        let what: String = format!(
                            "{i}: {width}x{height} {h}x{v}, {how}, {format:?}, lenient: {is_lenient}"
                        );
                        let image = decoder().and_then(|mut decoder| {
                            decoder.set_output_format(format);
                            decoder.decode_image()
                        });
                        match (image, &read) {
                            (Ok(image), Ok(warnings)) => {
                                let step: usize = format.bytes_per_pixel();
                                let is_same: bool = image.data.len() == step * rows.len()
                                    && image
                                        .data
                                        .chunks_exact(step)
                                        .zip(&rows)
                                        .all(|(pixel, gray)| pixel.iter().all(|c| c == gray));
                                assert!(is_same, "{what}: other samples");
                                assert_eq!(&image.warnings, warnings, "{what}");
                                alike[usize::from(damages > 0)] += 1;
                            }
                            (image, _) => {
                                let found: String = format!("{:?}", image.err());
                                assert_eq!(found, format!("{:?}", read.as_ref().err()), "{what}");
                                assert!(damages > 0, "{what}: {found}");
                            }
                        }
                    }
                }
            }
        }
        let least: usize = if cfg!(miri) { 1 } else { 1000 };
        assert!(alike.iter().all(|&count| count >= least), "{alike:?}");
    }

    /// Whole decodes of sound and damaged files with every setting that chooses
    /// another way through the row loops: pixels, planes, warnings and errors are
    /// those of the decoder of single symbols.
    #[test]
    fn decodes_with_runs_equal_those_without() {
        let mut random = Random(4);
        let (count, most): (usize, usize) = if cfg!(miri) { (1, 24) } else { (300, 200) };
        let mut from_runs: [usize; 2] = [0; 2];
        for i in 0..count {
            let (width, height) = (1 + random.below(most), 1 + random.below(most));
            let is_gray: bool = random.one_in(5);
            let subsampling: Subsampling = [
                Subsampling::S420,
                Subsampling::S444,
                Subsampling::S422,
                Subsampling::S440,
                Subsampling::S411,
                Subsampling::S441,
                Subsampling::S410,
            ][random.below(7)];
            let mut jpeg: Vec<u8> = if !is_gray && random.one_in(4) {
                let (h, v) = [(1, 1), (2, 1), (1, 2), (2, 2)][random.below(4)];
                random_scans(&mut random, width, height, h, v)
            } else {
                let (format, channels) = if is_gray {
                    (PixelFormat::Grayscale, 1)
                } else {
                    (PixelFormat::Rgb, 3)
                };
                let pixels: Vec<u8> = picture(&mut random, width, height, channels);
                Encoder::new(&pixels, width, height, format)
                    .quality([20, 75, 90, 100][random.below(4)])
                    .subsampling(subsampling)
                    .optimize_huffman(random.one_in(2))
                    .restart_blocks([0, 0, 0, 1, 2, 5, 40][random.below(7)])
                    .encode()
                    .unwrap()
            };
            let begin: usize = segments(&jpeg).last().unwrap().1.end;
            for damages in 0..3 {
                let how: &str = if damages > 0 {
                    damage(&mut random, &mut jpeg, begin)
                } else {
                    "sound"
                };
                let settings: Settings = Settings::random(&mut random, width, height, is_gray);
                let what: String =
                    format!("{i}: {width}x{height} {subsampling:?}, {how}, {settings:?}");
                let (expected, none) = with_runs_from(usize::MAX, || settings.decode(&jpeg));
                assert_eq!(none, 0, "{what}");
                let (found, mcus) = with_runs_from(0, || settings.decode(&jpeg));
                from_runs[usize::from(damages > 0)] += mcus;
                for (part, (found, expected)) in found.iter().zip(&expected).enumerate() {
                    assert_eq!(found.0, expected.0, "{what}: part {part}");
                    assert!(
                        found.1 == expected.1,
                        "{what}: other samples in part {part}"
                    );
                }
            }
        }
        // The comparison would mean nothing without MCUs from runs.
        let least: usize = match (IS_USED, cfg!(miri)) {
            (false, _) => 0,
            (true, true) => 1,
            (true, false) => 100_000,
        };
        assert!(from_runs.iter().all(|&mcus| mcus >= least), "{from_runs:?}");
    }
}

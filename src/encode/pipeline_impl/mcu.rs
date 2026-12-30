//! The blocks of an interleaved scan, MCU by MCU.

use super::block_dct::{BlockDct, Plane};
use super::{vec, BitWriter, HuffTable, HuffmanEncoder, Vec};
use crate::encode::huff_opt::{gather_ac_symbols, gather_dc_symbol};
use core::ops::Range;

/// One component of a scan: how its blocks are made and where they lie.
pub(super) struct ScanComponent<'a> {
    pub(super) dct: &'a BlockDct,
    /// Columns and rows of the plane that make one sample of the component.
    pub(super) step: (usize, usize),
    /// Columns and rows of blocks in an MCU: the sampling factors.
    pub(super) factors: (usize, usize),
    /// Columns and rows of blocks with samples of the picture, libjpeg's
    /// `width_in_blocks` and `height_in_blocks`.
    pub(super) size: (usize, usize),
}

impl ScanComponent<'_> {
    pub(super) fn blocks_per_mcu(&self) -> usize {
        self.factors.0 * self.factors.1
    }

    /// Fills `blocks` with the component's blocks of the MCUs `mcus` in MCU row
    /// `row`: one row of blocks behind the other, each from left to right.
    ///
    /// A block outside the picture is a dummy (`jccoefct.c`): it has no AC
    /// coefficients and the DC of the block that is coded before it. `last_dc`
    /// is that DC for the first block, and becomes the DC of the last one. It
    /// matters only for a gray plane from a caller that is smaller than the
    /// picture: in every other case an MCU starts with a real block.
    pub(super) fn transform(
        &self,
        plane: Plane<'_>,
        row: usize,
        mcus: Range<usize>,
        last_dc: &mut i16,
        blocks: &mut [[i16; 64]],
    ) {
        let (h, v): (usize, usize) = self.factors;
        let first_column: usize = mcus.start * h;
        let first_row: usize = row * v;
        let columns: usize = mcus.len() * h;
        let real_columns: usize = self.size.0.saturating_sub(first_column).min(columns);
        let real_rows: usize = self.size.1.saturating_sub(first_row).min(v);

        for index in 0..real_rows {
            self.dct.row(
                plane,
                self.step,
                8 * self.step.0 * first_column,
                8 * self.step.1 * (first_row + index),
                &mut blocks[index * columns..][..real_columns],
            );
        }

        if real_columns == columns && real_rows == v {
            *last_dc = blocks[v * columns - 1][0];
            return;
        }
        for mcu in 0..mcus.len() {
            for block_row in 0..v {
                for column in mcu * h..(mcu + 1) * h {
                    let block: &mut [i16; 64] = &mut blocks[block_row * columns + column];
                    if block_row >= real_rows || column >= real_columns {
                        *block = [0; 64];
                        block[0] = *last_dc;
                    }
                    *last_dc = block[0];
                }
            }
        }
    }
}

/// The components of a picture of `width` by `height` samples: one whose blocks
/// tile the MCU, `h` by `v` of them, and with a transform for `chroma` two that
/// have a single block in it.
///
/// Every component is made from a plane with the picture's resolution.
pub(super) fn frame_components<'a>(
    luma: &'a BlockDct,
    chroma: Option<&'a BlockDct>,
    (h, v): (usize, usize),
    (width, height): (usize, usize),
) -> Vec<ScanComponent<'a>> {
    let mut components: Vec<ScanComponent> = vec![ScanComponent {
        dct: luma,
        step: (1, 1),
        factors: (h, v),
        size: (width.div_ceil(8), height.div_ceil(8)),
    }];
    if let Some(dct) = chroma {
        for _ in 0..2 {
            components.push(ScanComponent {
                dct,
                step: (h, v),
                factors: (1, 1),
                size: (width.div_ceil(8 * h), height.div_ceil(8 * v)),
            });
        }
    }
    components
}

/// All blocks of each component, dummies included: `mcus_y` MCU rows of `mcus_x`
/// MCUs, laid out as by [`ScanComponent::transform`] for a whole MCU row.
pub(super) fn transform_planes(
    components: &[ScanComponent<'_>],
    planes: &[Plane<'_>],
    mcus_x: usize,
    mcus_y: usize,
) -> Vec<Vec<[i16; 64]>> {
    components
        .iter()
        .zip(planes)
        .map(|(component, &plane)| {
            let row_blocks: usize = mcus_x * component.blocks_per_mcu();
            let mut blocks: Vec<[i16; 64]> = vec![[0; 64]; row_blocks * mcus_y];
            for (row, line) in blocks.chunks_exact_mut(row_blocks).enumerate() {
                component.transform(plane, row, 0..mcus_x, &mut 0, line);
            }
            blocks
        })
        .collect()
}

/// The components of an interleaved scan, in the order of the scan.
pub(super) struct McuScan<'a> {
    pub(super) components: Vec<ScanComponent<'a>>,
    mcus_x: usize,
    pub(super) blocks_per_mcu: usize,
    /// How many MCUs are transformed together.
    together: usize,
    last_dc: Vec<i16>,
    /// The blocks of an MCU in the order of the scan.
    order: Vec<Place>,
}

/// Where [`McuScan::transform`] puts a block of an MCU.
struct Place {
    /// The number of its component.
    component: usize,
    /// How many blocks of the MCU lie in the rows of blocks before its own.
    before: usize,
    /// Its place in the MCU's part of the row, and how long that part is.
    column: usize,
    columns: usize,
}

impl<'a> McuScan<'a> {
    /// How many blocks are transformed before they are coded. Long runs of one
    /// kind of work take less time: against 4 MCUs, the size before, a photo of
    /// 1920x1080 took 3% less at 4:2:0 and 5% less at 4:4:4 on an i5-10400.
    /// These 12 KiB leave room for the samples in a first-level cache of 32 KiB.
    const TOGETHER: usize = 96;

    pub(super) fn new(components: Vec<ScanComponent<'a>>, mcus_x: usize) -> Self {
        let blocks_per_mcu: usize = components.iter().map(ScanComponent::blocks_per_mcu).sum();
        Self {
            mcus_x,
            blocks_per_mcu,
            together: (Self::TOGETHER / blocks_per_mcu).max(1),
            last_dc: vec![0; components.len()],
            order: Self::order(&components),
            components,
        }
    }

    /// The blocks of an MCU as an interleaved scan has them: component by
    /// component, and in each from left to right and from top to bottom.
    fn order(components: &[ScanComponent<'_>]) -> Vec<Place> {
        let mut order: Vec<Place> = Vec::new();
        for (component, &ScanComponent { factors, .. }) in components.iter().enumerate() {
            let (columns, rows): (usize, usize) = factors;
            for _ in 0..rows {
                let before: usize = order.len();
                order.extend((0..columns).map(|column| Place {
                    component,
                    before,
                    column,
                    columns,
                }));
            }
        }
        order
    }

    /// An MCU row in pieces, each for one call of [`Self::transform`].
    pub(super) fn pieces(&self) -> impl Iterator<Item = Range<usize>> {
        let (end, together): (usize, usize) = (self.mcus_x, self.together);
        (0..end)
            .step_by(together)
            .map(move |start| start..(start + together).min(end))
    }

    /// Room for the blocks of any piece.
    pub(super) fn staging(&self) -> Vec<[i16; 64]> {
        vec![[0; 64]; self.together.min(self.mcus_x) * self.blocks_per_mcu]
    }

    /// Fills `blocks` with the blocks of the MCUs `mcus` in MCU row `row`, one
    /// component behind the other. `planes` has a plane for each component.
    pub(super) fn transform(
        &mut self,
        planes: &[Plane<'_>],
        row: usize,
        mcus: Range<usize>,
        blocks: &mut [[i16; 64]],
    ) {
        let mut rest: &mut [[i16; 64]] = blocks;
        for ((component, &plane), last_dc) in
            self.components.iter().zip(planes).zip(&mut self.last_dc)
        {
            let (own, others) = rest.split_at_mut(mcus.len() * component.blocks_per_mcu());
            component.transform(plane, row, mcus.clone(), last_dc, own);
            rest = others;
        }
    }

    /// Transforms all `mcus_y` MCU rows of complete `planes`, piece by piece, and
    /// hands each piece to `visit` with the number of its MCUs.
    pub(super) fn transform_picture(
        &mut self,
        planes: &[Plane<'_>],
        mcus_y: usize,
        mut visit: impl FnMut(&Self, &[[i16; 64]], usize),
    ) {
        let mut staging: Vec<[i16; 64]> = self.staging();
        for row in 0..mcus_y {
            for mcus in self.pieces() {
                let count: usize = mcus.len();
                let blocks: &mut [[i16; 64]] = &mut staging[..count * self.blocks_per_mcu];
                self.transform(planes, row, mcus, blocks);
                visit(self, blocks, count);
            }
        }
    }

    /// Hands the blocks of the MCU `mcu` to `visit` in the order of the scan,
    /// each with the number of its component. `blocks` are `mcus` MCUs from
    /// [`Self::transform`].
    #[inline(always)]
    pub(super) fn for_each_block(
        &self,
        blocks: &[[i16; 64]],
        mcus: usize,
        mcu: usize,
        mut visit: impl FnMut(usize, &[i16; 64]),
    ) {
        // One loop, not one for each component and row: their ends would be
        // branches that the processor often guesses wrong.
        for place in &self.order {
            let block: usize = mcus * place.before + mcu * place.columns + place.column;
            visit(place.component, &blocks[block]);
        }
    }
}

/// Finds the MCUs that a restart marker stands before.
pub(super) struct Restarts {
    /// MCUs from one marker to the next, 0 for none at all.
    interval: u32,
    /// MCUs since the last marker.
    coded: u32,
    markers: u8,
}

impl Restarts {
    pub(super) fn new(interval: u16) -> Self {
        Self {
            interval: u32::from(interval),
            coded: 0,
            markers: 0,
        }
    }

    /// Counts the next `mcus` MCUs, of which only the first can follow a
    /// marker. Returns that marker's number, 0 to 7.
    #[inline]
    pub(super) fn advance(&mut self, mcus: u32) -> Option<u8> {
        if self.interval == 0 {
            return None;
        }
        let marker: Option<u8> = (self.coded == self.interval).then_some(self.markers & 7);
        if marker.is_some() {
            self.markers = self.markers.wrapping_add(1);
            self.coded = 0;
        }
        self.coded += mcus;
        marker
    }
}

/// Codes the blocks of a sequential scan with Huffman tables.
pub(super) struct ScanCoder<'a> {
    /// The DC and the AC table of each component.
    tables: Vec<[&'a HuffTable; 2]>,
    prev_dc: Vec<i16>,
    restarts: Restarts,
}

impl<'a> ScanCoder<'a> {
    pub(super) fn new(tables: Vec<[&'a HuffTable; 2]>, restart_interval: u16) -> Self {
        Self {
            prev_dc: vec![0; tables.len()],
            tables,
            restarts: Restarts::new(restart_interval),
        }
    }

    /// Codes `mcus` MCUs from [`McuScan::transform`], and the restart markers
    /// between them.
    pub(super) fn code(
        &mut self,
        writer: &mut BitWriter,
        scan: &McuScan<'_>,
        blocks: &[[i16; 64]],
        mcus: usize,
    ) {
        for mcu in 0..mcus {
            self.start_mcus(writer, 1);
            #[cfg(all(target_arch = "x86_64", feature = "simd"))]
            if writer.spare_capacity() >= 512 * scan.blocks_per_mcu {
                let ac_tier = writer.ac_tier();
                // SAFETY: `begin_block` sees to 512 bytes for each block, more
                // than one can take, and its state goes back to the same writer
                // before that is used again. The tier is the writer's own.
                unsafe {
                    let (mut bits, mut free, mut end) =
                        writer.begin_block(512 * scan.blocks_per_mcu);
                    scan.for_each_block(blocks, mcus, mcu, |component, block| {
                        let [dc, ac] = self.tables[component];
                        HuffmanEncoder::encode_block_hoisted(
                            &mut bits,
                            &mut free,
                            &mut end,
                            ac_tier,
                            block,
                            &mut self.prev_dc[component],
                            dc,
                            ac,
                        );
                    });
                    writer.end_block(bits, free, end);
                }
                continue;
            }
            self.code_mcu(writer, scan, blocks, mcus, mcu);
        }
    }

    /// Codes one MCU and asks for room block by block. On x86-64 this is for
    /// the end of the buffer: the way above needs room for a whole MCU of the
    /// longest codes, and a small file's buffer would grow for nothing.
    #[cfg_attr(all(target_arch = "x86_64", feature = "simd"), cold, inline(never))]
    fn code_mcu(
        &mut self,
        writer: &mut BitWriter,
        scan: &McuScan<'_>,
        blocks: &[[i16; 64]],
        mcus: usize,
        mcu: usize,
    ) {
        scan.for_each_block(blocks, mcus, mcu, |component, block| {
            let [dc, ac] = self.tables[component];
            HuffmanEncoder::encode_block(writer, block, &mut self.prev_dc[component], dc, ac);
        });
    }

    /// Counts the next `mcus` MCUs and writes the restart marker before them,
    /// if there is one.
    pub(super) fn start_mcus(&mut self, writer: &mut BitWriter, mcus: u32) {
        if let Some(marker) = self.restarts.advance(mcus) {
            writer.flush_restart();
            writer.write_restart_marker(marker);
            self.prev_dc.fill(0);
        }
    }
}

/// Counts the symbols that [`ScanCoder`] writes.
pub(super) struct SymbolCounter {
    /// Counts of the DC and the AC symbols for each pair of tables.
    pub(super) counts: Vec<[[u32; 257]; 2]>,
    /// The pair of tables that each component uses.
    pairs: Vec<usize>,
    prev_dc: Vec<i16>,
    restarts: Restarts,
}

impl SymbolCounter {
    /// `pairs` names the pair of tables that each component uses, from 0 on.
    pub(super) fn new(pairs: Vec<usize>, restart_interval: u16) -> Self {
        Self {
            counts: vec![[[0; 257]; 2]; pairs.iter().max().map_or(0, |last| last + 1)],
            prev_dc: vec![0; pairs.len()],
            pairs,
            restarts: Restarts::new(restart_interval),
        }
    }

    /// Counts the symbols of `mcus` MCUs from [`McuScan::transform`].
    pub(super) fn add(&mut self, scan: &McuScan<'_>, blocks: &[[i16; 64]], mcus: usize) {
        for mcu in 0..mcus {
            if self.restarts.advance(1).is_some() {
                self.prev_dc.fill(0);
            }
            scan.for_each_block(blocks, mcus, mcu, |component, block| {
                let [dc, ac] = &mut self.counts[self.pairs[component]];
                gather_dc_symbol(block[0].wrapping_sub(self.prev_dc[component]), dc);
                self.prev_dc[component] = block[0];
                gather_ac_symbols(block, ac);
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::DctMethod;
    use super::*;

    const SAMPLINGS: [(usize, usize); 8] = [
        (1, 1),
        (2, 1),
        (2, 2),
        (1, 2),
        (4, 1),
        (1, 4),
        (4, 2),
        (2, 4),
    ];

    /// The sample that fills the block in `column` and `row` of a component.
    fn sample(component: usize, column: usize, row: usize) -> u8 {
        (component * 80 + row * 13 + column) as u8
    }

    /// The numbers of the components and the DC coefficients of a scan, as
    /// `compress_data` of `jccoefct.c` puts them together.
    fn reference(
        sizes: &[((usize, usize), (usize, usize))],
        mcus_x: usize,
        mcus_y: usize,
    ) -> Vec<(usize, i16)> {
        let mut blocks: Vec<(usize, i16)> = Vec::new();
        let mut last_dc: Vec<i16> = vec![0; sizes.len()];
        for mcu in 0..mcus_x * mcus_y {
            let (mcu_y, mcu_x): (usize, usize) = (mcu / mcus_x, mcu % mcus_x);
            for (component, &((h, v), (columns, rows))) in sizes.iter().enumerate() {
                for place in 0..h * v {
                    let column: usize = mcu_x * h + place % h;
                    let row: usize = mcu_y * v + place / h;
                    if column < columns && row < rows {
                        // Eight times the average, which is what steps of 1 leave.
                        last_dc[component] = 8 * (i16::from(sample(component, column, row)) - 128);
                    }
                    blocks.push((component, last_dc[component]));
                }
            }
        }
        blocks
    }

    /// Pictures whose blocks have one value each, in all samplings, with and
    /// without a part of an MCU at the edges, and pieces of any length.
    #[test]
    fn blocks_come_in_the_order_of_the_scan_with_dummies_outside_the_picture() {
        let simd = crate::simd::detect_encoder();
        let dct = BlockDct::new(&simd, DctMethod::IsLow, &[1; 64]);
        for (h, v) in SAMPLINGS {
            // Miri takes minutes for all of them. It gets one row of MCUs, the
            // last of them partly outside the picture.
            if cfg!(miri) && !matches!((h, v), (1, 1) | (2, 2)) {
                continue;
            }
            let shapes = [
                (h + 1, v),
                (1, 1),
                (2 * h + 1, 2 * v),
                (5 * h, v + 1),
                (9 * h, v),
            ];
            for &(columns, rows) in &shapes[..if cfg!(miri) { 1 } else { shapes.len() }] {
                // The last blocks have seven of their eight columns and lines.
                let (width, height): (usize, usize) = (8 * columns - 1, 8 * rows - 1);
                let (mcus_x, mcus_y): (usize, usize) = (columns.div_ceil(h), rows.div_ceil(v));
                for has_chroma in [false, true] {
                    let mut sizes = vec![((h, v), (columns, rows))];
                    if has_chroma {
                        sizes.extend([((1, 1), (mcus_x, mcus_y)); 2]);
                    }
                    let samples: Vec<Vec<u8>> = (0..sizes.len())
                        .map(|component| {
                            // The area of the picture that makes a block.
                            let (across, down): (usize, usize) = if component == 0 {
                                (8, 8)
                            } else {
                                (8 * h, 8 * v)
                            };
                            (0..width * height)
                                .map(|i| sample(component, i % width / across, i / width / down))
                                .collect()
                        })
                        .collect();
                    let planes: Vec<Plane> = samples
                        .iter()
                        .map(|samples| Plane::whole(samples, width, height))
                        .collect();
                    let components = || {
                        frame_components(&dct, has_chroma.then_some(&dct), (h, v), (width, height))
                    };
                    let wanted: Vec<(usize, i16)> = reference(&sizes, mcus_x, mcus_y);
                    let name = format!("{h}x{v}, {columns}x{rows} blocks, chroma: {has_chroma}");

                    let mut found: Vec<(usize, i16)> = Vec::new();
                    let mut collect = |scan: &McuScan, blocks: &[[i16; 64]], mcus: usize| {
                        for mcu in 0..mcus {
                            scan.for_each_block(blocks, mcus, mcu, |component, block| {
                                assert_eq!(block[1..], [0; 63], "{name}: AC coefficients");
                                found.push((component, block[0]));
                            });
                        }
                    };
                    McuScan::new(components(), mcus_x).transform_picture(
                        &planes,
                        mcus_y,
                        &mut collect,
                    );
                    for together in 1..=mcus_x {
                        let mut scan = McuScan::new(components(), mcus_x);
                        let mut blocks = vec![[0; 64]; together * scan.blocks_per_mcu];
                        for row in 0..mcus_y {
                            for start in (0..mcus_x).step_by(together) {
                                let mcus = start..(start + together).min(mcus_x);
                                let blocks = &mut blocks[..mcus.len() * scan.blocks_per_mcu];
                                scan.transform(&planes, row, mcus.clone(), blocks);
                                collect(&scan, blocks, mcus.len());
                            }
                        }
                    }
                    for (pass, found) in found.chunks(wanted.len()).enumerate() {
                        assert_eq!(found, wanted, "{name}, {pass} MCUs in a piece");
                    }
                    assert_eq!(found.len(), wanted.len() * (1 + mcus_x), "{name}");
                }
            }
        }
    }

    /// On x86-64 the room left in the buffer decides how an MCU is coded.
    #[test]
    fn a_buffer_that_fills_up_does_not_change_the_code() {
        use crate::encode::huffman_encode::build_huff_table;
        use crate::encode::tables::*;

        let luma = [
            build_huff_table(&DC_LUMINANCE_BITS, &DC_LUMINANCE_VALUES),
            build_huff_table(&AC_LUMINANCE_BITS, &AC_LUMINANCE_VALUES),
        ];
        let chroma = [
            build_huff_table(&DC_CHROMINANCE_BITS, &DC_CHROMINANCE_VALUES),
            build_huff_table(&AC_CHROMINANCE_BITS, &AC_CHROMINANCE_VALUES),
        ];
        let simd = crate::simd::detect_encoder();
        let dct = BlockDct::new(&simd, DctMethod::IsLow, &[1; 64]);
        const MCUS: usize = if cfg!(miri) { 8 } else { 60 };
        let components = frame_components(&dct, Some(&dct), (2, 2), (16 * MCUS, 16));
        let scan = McuScan::new(components, MCUS);
        let mut state: u32 = 1;
        let blocks: Vec<[i16; 64]> = (0..MCUS * scan.blocks_per_mcu)
            .map(|_| {
                core::array::from_fn(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let magnitude: i16 = (state >> 22) as i16 >> (state >> 8 & 15);
                    if state >> 7 & 1 == 0 {
                        magnitude
                    } else {
                        -magnitude
                    }
                })
            })
            .collect();
        let code = |capacity: usize| -> Vec<u8> {
            let mut writer = BitWriter::new(capacity);
            let tables = [&luma, &chroma, &chroma].map(|[dc, ac]| [dc, ac]);
            ScanCoder::new(tables.to_vec(), 7).code(&mut writer, &scan, &blocks, MCUS);
            writer.flush();
            writer.data().to_vec()
        };
        let roomy: Vec<u8> = code(1 << 20);
        assert!(roomy.len() > 300 * MCUS, "{} bytes", roomy.len());
        assert_eq!(code(0), roomy);
    }

    #[test]
    fn restart_markers_stand_between_intervals_and_count_from_0_to_7() {
        let mut restarts = Restarts::new(3);
        let markers: Vec<(u32, u8)> = (0..31)
            .filter_map(|mcu| restarts.advance(1).map(|marker| (mcu, marker)))
            .collect();
        let numbers = [0, 1, 2, 3, 4, 5, 6, 7, 0, 1];
        let expected: Vec<(u32, u8)> = (1..).map(|n| 3 * n).zip(numbers).collect();
        assert_eq!(markers, expected);

        let mut in_runs = Restarts::new(4);
        assert_eq!(
            [4, 1, 3, 4].map(|mcus| in_runs.advance(mcus)),
            [None, Some(0), None, Some(1)]
        );

        let mut none = Restarts::new(0);
        assert!((0..9).all(|_| none.advance(7).is_none()));
    }
}

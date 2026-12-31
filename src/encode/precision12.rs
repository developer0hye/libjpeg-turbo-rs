//! SOF1 compression. Packed RGB, padded input rows and raw component
//! planes share the 12-bit FDCT and two-pass optimized Huffman writer.

use super::huff_opt;
use super::huffman_encode::{build_huff_table, BitWriter, HuffTable, HuffmanEncoder};
use super::{marker_writer, tables};
use crate::common::error::{JpegError, Result};
use crate::common::layout::checked_span;
use crate::common::try_alloc::{try_filled_vec, try_reserved_vec, try_with_capacity};
use crate::common::types::Subsampling;
use alloc::{format, vec::Vec};

pub(crate) fn dimensions(width: usize, height: usize) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(JpegError::CorruptData(
            "image dimensions must be non-zero".into(),
        ));
    }
    if width > u16::MAX as usize || height > u16::MAX as usize {
        return Err(JpegError::Unsupported(format!(
            "12-bit frame {width}x{height} exceeds JPEG dimensions"
        )));
    }
    Ok(())
}

pub(crate) fn row_length(width: usize, height: usize, components: usize) -> Result<usize> {
    dimensions(width, height)?;
    if !matches!(components, 1 | 3) {
        return Err(JpegError::Unsupported(format!(
            "12-bit compression supports 1 or 3 components, got {components}"
        )));
    }
    Ok(width * components)
}

struct Histogram {
    dc: [u32; 257],
    ac: [u32; 257],
}

impl Histogram {
    fn new() -> Self {
        Self {
            dc: [0; 257],
            ac: [0; 257],
        }
    }
}

struct Codebook {
    bits: [u8; 17],
    symbols: Vec<u8>,
    table: HuffTable,
    entropy_bits: u64,
}

impl Codebook {
    fn new(first: &[u32; 257], second: Option<&[u32; 257]>) -> Self {
        let hist = core::array::from_fn(|i| {
            u64::from(first[i]) + second.map_or(0, |counts| u64::from(counts[i]))
        });
        let (bits, symbols) = huff_opt::gen_wide_table(&hist);
        let table = build_huff_table(&bits, &symbols);
        // The low nibble holds the magnitude size for both DC and AC.
        let entropy_bits = hist
            .iter()
            .zip(&table.ehufsi)
            .enumerate()
            .map(|(symbol, (&count, &length))| count * (u64::from(length) + (symbol & 15) as u64))
            .sum();
        Self {
            bits,
            symbols,
            table,
            entropy_bits,
        }
    }

    fn write(&self, dst: &mut Vec<u8>, class: u8, id: u8) {
        marker_writer::write_dht(dst, class, id, &self.bits, &self.symbols);
    }
}

struct Codes {
    dc: Codebook,
    ac: Codebook,
}

impl Codes {
    fn new(first: &Histogram, second: Option<&Histogram>) -> Self {
        Self {
            dc: Codebook::new(&first.dc, second.map(|h| &h.dc)),
            ac: Codebook::new(&first.ac, second.map(|h| &h.ac)),
        }
    }

    fn estimated_bytes(&self) -> u64 {
        (self.dc.entropy_bits + self.ac.entropy_bits).div_ceil(8)
            + (self.dc.symbols.len() + self.ac.symbols.len()) as u64
    }

    fn write(&self, dst: &mut Vec<u8>, id: u8) {
        self.dc.write(dst, 0, id);
        self.ac.write(dst, 1, id);
    }

    fn emit(&self, writer: &mut BitWriter, block: &[i16; 64], previous: &mut i16) {
        HuffmanEncoder::encode_block(writer, block, previous, &self.dc.table, &self.ac.table);
    }
}

/// 12-bit FDCT coefficients can exceed i16. Keep them wide until after
/// division and quantize in natural order before the zigzag permutation.
struct Quantizer {
    divisor: [u32; 64],
    reciprocal: [u32; 64],
}

impl Quantizer {
    fn new(table: &[u16; 64]) -> Self {
        let divisor = scale_quant_for_fdct(table).map(u32::from);
        let reciprocal = divisor.map(|q| (1u64 << 32).div_ceil(u64::from(q)) as u32);
        Self {
            divisor,
            reciprocal,
        }
    }

    fn apply(&self, values: &[i32; 64]) -> [i16; 64] {
        let mut natural = [0i16; 64];
        for i in 0..64 {
            let d = self.divisor[i];
            let n = values[i].unsigned_abs() + (d >> 1);
            // n < 2^32, so multiplying by ceil(2^32/d) overshoots
            // floor(n/d) by at most one. d <= 65535, so the product
            // used to correct the estimate fits u32 even at i32::MIN.
            let estimate = ((u64::from(n) * u64::from(self.reciprocal[i])) >> 32) as u32;
            let magnitude = estimate - u32::from(estimate * d > n);
            natural[i] = if values[i] < 0 {
                -(magnitude as i32) as i16
            } else {
                magnitude as i16
            };
        }
        tables::ZIGZAG_ORDER.map(|i| natural[i])
    }
}

struct Encoder {
    width: usize,
    height: usize,
    columns: usize,
    rows: usize,
    h: usize,
    v: usize,
    color: bool,
    quant: [[u16; 64]; 2],
    divisors: [Quantizer; 2],
    // At most 8192² blocks × 63 AC symbols fit in u32 for each
    // component. Sum Cb and Cr in u64 only when building their tables.
    hist: [Histogram; 3],
    previous: [i16; 3],
    blocks: Vec<[i16; 64]>,
}

impl Encoder {
    fn new(
        width: usize,
        height: usize,
        color: bool,
        quality: u8,
        sampling: Subsampling,
    ) -> Result<Self> {
        let (h, v) = if color {
            sampling.sampling_factors()
        } else {
            (1, 1)
        };
        let (h, v) = (usize::from(h), usize::from(v));
        let columns = width.div_ceil(h * 8);
        let rows = height.div_ceil(v * 8);
        let count = checked_span(
            &[columns, rows, h * v + if color { 2 } else { 0 }],
            "12-bit block grid",
        )?;
        let luma = tables::quality_scale_quant_table_ext(
            &tables::STD_LUMINANCE_QUANT_TABLE,
            quality,
            false,
        );
        let chroma = if color {
            tables::quality_scale_quant_table_ext(
                &tables::STD_CHROMINANCE_QUANT_TABLE,
                quality,
                false,
            )
        } else {
            [1; 64]
        };
        Ok(Self {
            width,
            height,
            columns,
            rows,
            h,
            v,
            color,
            quant: [luma, chroma],
            divisors: [Quantizer::new(&luma), Quantizer::new(&chroma)],
            hist: core::array::from_fn(|_| Histogram::new()),
            previous: [0; 3],
            blocks: try_with_capacity(count, "12-bit block grid")?,
        })
    }

    #[inline]
    fn store(&mut self, component: usize, block: [i16; 64]) {
        let hist = &mut self.hist[component];
        huff_opt::gather_dc_symbol(
            block[0].wrapping_sub(self.previous[component]),
            &mut hist.dc,
        );
        self.previous[component] = block[0];
        huff_opt::gather_ac_symbols(&block, &mut hist.ac);
        self.blocks.push(block);
    }

    /// Codes a block that lies outside the picture. It repeats the previous DC.
    fn pad(&mut self, component: usize) {
        let mut block = [0; 64];
        block[0] = self.previous[component];
        self.store(component, block);
    }

    #[inline]
    fn transform(&mut self, component: usize, input: &[i16; 64]) {
        let mut transformed = [0i32; 64];
        fdct_12bit(input, &mut transformed);
        let quantized = self.divisors[usize::from(component != 0)].apply(&transformed);
        self.store(component, quantized);
    }

    fn finish(self, precision: u8) -> Result<Vec<u8>> {
        let luma = Codes::new(&self.hist[0], None);
        let chroma = self
            .color
            .then(|| Codes::new(&self.hist[1], Some(&self.hist[2])));
        let bytes = luma.estimated_bytes() + chroma.as_ref().map_or(0, Codes::estimated_bytes);
        // The histogram excludes stuffed bytes. Leave extra room for them,
        // the fixed headers and the bit writer's final block reservation.
        let estimate = bytes + bytes / 16 + 1024;
        let capacity = usize::try_from(estimate).map_err(|_| JpegError::LimitExceeded {
            what: "12-bit JPEG capacity",
            actual: estimate,
            limit: usize::MAX as u64,
        })?;
        let mut dst = try_reserved_vec(capacity, "12-bit JPEG")?;
        marker_writer::write_soi(&mut dst);
        marker_writer::write_app0_jfif(&mut dst);
        marker_writer::write_dqt(&mut dst, 0, &self.quant[0]);
        if self.color {
            marker_writer::write_dqt(&mut dst, 1, &self.quant[1]);
        }
        let components = [
            (1, self.h as u8, self.v as u8, 0),
            (2, 1, 1, 1),
            (3, 1, 1, 1),
        ];
        let count = if self.color { 3 } else { 1 };
        write_sof_precision(
            &mut dst,
            self.width as u16,
            self.height as u16,
            precision,
            &components[..count],
        );
        luma.write(&mut dst, 0);
        if let Some(chroma) = &chroma {
            chroma.write(&mut dst, 1);
        }
        marker_writer::write_sos(&mut dst, &[(1, 0, 0), (2, 1, 1), (3, 1, 1)][..count]);
        let mut writer = BitWriter::from_prefix(dst);
        let mut previous = [0i16; 3];
        if let Some(chroma) = chroma {
            // The MCU order determines the component, so coefficients need
            // no per-block tag and stay contiguous in memory.
            let luma_blocks = self.h * self.v;
            for mcu in self.blocks.chunks_exact(luma_blocks + 2) {
                for block in &mcu[..luma_blocks] {
                    luma.emit(&mut writer, block, &mut previous[0]);
                }
                chroma.emit(&mut writer, &mcu[luma_blocks], &mut previous[1]);
                chroma.emit(&mut writer, &mcu[luma_blocks + 1], &mut previous[2]);
            }
        } else {
            for block in &self.blocks {
                luma.emit(&mut writer, block, &mut previous[0]);
            }
        }
        let mut dst = writer.into_vec();
        marker_writer::write_eoi(&mut dst);
        Ok(dst)
    }
}

/// The row callback accepts both contiguous and individually padded inputs.
/// Only the active samples are read.
pub(crate) fn packed<'a>(
    row: impl Fn(usize) -> &'a [i16],
    width: usize,
    height: usize,
    components: usize,
    quality: u8,
    sampling: Subsampling,
    precision: u8,
) -> Result<Vec<u8>> {
    let mut encoder = Encoder::new(width, height, components == 3, quality, sampling)?;
    if components == 1 {
        for by in 0..encoder.rows {
            for bx in 0..encoder.columns {
                let block = edge_block(&row, width, height, bx * 8, by * 8);
                encoder.transform(0, &block);
            }
        }
    } else {
        encoder.color_rows(row)?;
    }
    encoder.finish(precision)
}

/// jccolor.c RGB to YCbCr using 12-bit samples. The half-unit correction
/// for Cb and Cr keeps the maximum result representable.
fn convert(src: &[i16], y: &mut [i16], cb: &mut [i16], cr: &mut [i16]) {
    const CENTER: i32 = 2048 << 16;
    for (((px, yy), bb), rr) in src.chunks_exact(3).zip(y).zip(cb).zip(cr) {
        let r = i32::from(px[0].clamp(0, 4095));
        let g = i32::from(px[1].clamp(0, 4095));
        let b = i32::from(px[2].clamp(0, 4095));
        *yy = ((19595 * r + 38470 * g + 7471 * b + 32768) >> 16) as i16;
        *bb = ((-11059 * r - 21709 * g + 32768 * b + CENTER + 32767) >> 16) as i16;
        *rr = ((32768 * r - 27439 * g - 5329 * b + CENTER + 32767) >> 16) as i16;
    }
}

impl Encoder {
    fn color_rows<'a>(&mut self, row: impl Fn(usize) -> &'a [i16]) -> Result<()> {
        let (h, v) = (self.h, self.v);
        let stride = self.columns * h * 8;
        let lines = v * 8;
        let size = stride * lines;
        let mut converted = try_filled_vec(size * 3, 0i16, "12-bit color rows")?;
        let (y, chroma) = converted.split_at_mut(size);
        let (cb, cr) = chroma.split_at_mut(size);
        let chroma_stride = self.columns * 8;
        let reduced = if h * v == 1 { 0 } else { chroma_stride * 8 };
        let mut reduced_rows = try_filled_vec(reduced * 2, 0i16, "12-bit sampled rows")?;
        let (cb_down, cr_down) = reduced_rows.split_at_mut(reduced);
        for by in 0..self.rows {
            let active = (self.height - by * lines).min(lines);
            for r in 0..active {
                let start = r * stride;
                let end = start + self.width;
                convert(
                    &row(by * lines + r)[..self.width * 3],
                    &mut y[start..end],
                    &mut cb[start..end],
                    &mut cr[start..end],
                );
                if self.width != stride {
                    for plane in [&mut *y, &mut *cb, &mut *cr] {
                        let edge = plane[end - 1];
                        plane[end..start + stride].fill(edge);
                    }
                }
            }
            for r in active..lines {
                for plane in [&mut *y, &mut *cb, &mut *cr] {
                    plane.copy_within((active - 1) * stride..active * stride, r * stride);
                }
            }
            let (cb_plane, cr_plane): (&[i16], &[i16]) = if reduced == 0 {
                (cb, cr)
            } else {
                reduce(cb, stride, active, h, v, cb_down);
                reduce(cr, stride, active, h, v, cr_down);
                (cb_down, cr_down)
            };
            for bx in 0..self.columns {
                for vy in 0..v {
                    for hx in 0..h {
                        let x = (bx * h + hx) * 8;
                        if x >= self.width || vy * 8 >= active {
                            self.pad(0);
                        } else {
                            self.transform(0, &padded_block(y, stride, x, vy * 8));
                        }
                    }
                }
                self.transform(1, &padded_block(cb_plane, chroma_stride, bx * 8, 0));
                self.transform(2, &padded_block(cr_plane, chroma_stride, bx * 8, 0));
            }
        }
        Ok(())
    }
}

fn reduce(src: &[i16], stride: usize, active: usize, h: usize, v: usize, dst: &mut [i16]) {
    match (h, v) {
        (2, 1) => box_rows::<2, 1>(src, stride, active, dst),
        (2, 2) => box_rows::<2, 2>(src, stride, active, dst),
        (1, 2) => box_rows::<1, 2>(src, stride, active, dst),
        (4, 1) => box_rows::<4, 1>(src, stride, active, dst),
        (1, 4) => box_rows::<1, 4>(src, stride, active, dst),
        (4, 2) => box_rows::<4, 2>(src, stride, active, dst),
        (2, 4) => box_rows::<2, 4>(src, stride, active, dst),
        _ => unreachable!("sampling_factors returns a supported ratio"),
    }
}

/// jcsample.c uses alternating bias for h2v1 and h2v2. Larger boxes
/// round half up. jcprepct.c duplicates the last *sampled* row when the
/// bottom iMCU row extends beyond the last sample group.
fn box_rows<const H: usize, const V: usize>(
    src: &[i16],
    stride: usize,
    active: usize,
    dst: &mut [i16],
) {
    let width = stride / H;
    let rows = active.div_ceil(V);
    for (input, output) in src
        .chunks_exact(stride * V)
        .zip(dst.chunks_exact_mut(width))
        .take(rows)
    {
        for (x, out) in output.iter_mut().enumerate() {
            let mut sum = 0i32;
            for dy in 0..V {
                for dx in 0..H {
                    sum += i32::from(input[dy * stride + x * H + dx]);
                }
            }
            let bias = match (H, V) {
                (2, 1) => x & 1,
                (2, 2) => 1 + (x & 1),
                _ => H * V / 2,
            };
            *out = ((sum + bias as i32) / (H * V) as i32) as i16;
        }
    }
    for r in rows..8 {
        dst.copy_within((rows - 1) * width..rows * width, r * width);
    }
}

#[inline]
fn padded_block(plane: &[i16], stride: usize, x: usize, y: usize) -> [i16; 64] {
    let mut block = [0i16; 64];
    for (r, dst) in block.chunks_exact_mut(8).enumerate() {
        let offset = (y + r) * stride + x;
        for (out, &value) in dst.iter_mut().zip(&plane[offset..offset + 8]) {
            *out = value - 2048;
        }
    }
    block
}

#[inline]
fn edge_block<'a>(
    row: &impl Fn(usize) -> &'a [i16],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
) -> [i16; 64] {
    let mut block = [0i16; 64];
    for (r, dst) in block.chunks_exact_mut(8).enumerate() {
        let src = row((y + r).min(height - 1));
        if x + 8 <= width {
            for (out, &value) in dst.iter_mut().zip(&src[x..x + 8]) {
                *out = value.clamp(0, 4095) - 2048;
            }
        } else {
            for (i, out) in dst.iter_mut().enumerate() {
                *out = src[(x + i).min(width - 1)].clamp(0, 4095) - 2048;
            }
        }
    }
    block
}

/// Raw callers can supply already padded samples. Only replicate edges
/// beyond the caller's plane, as in the original raw API.
pub(crate) fn raw(
    planes: &[&[i16]],
    widths: &[usize],
    heights: &[usize],
    width: usize,
    height: usize,
    quality: u8,
    sampling: Subsampling,
) -> Result<Vec<u8>> {
    let mut encoder = Encoder::new(width, height, planes.len() == 3, quality, sampling)?;
    for by in 0..encoder.rows {
        for bx in 0..encoder.columns {
            for (c, &plane) in planes.iter().enumerate() {
                let (h, v) = if c == 0 {
                    (encoder.h, encoder.v)
                } else {
                    (1, 1)
                };
                let stride = widths[c];
                let row = |r: usize| &plane[r * stride..(r + 1) * stride];
                for vy in 0..v {
                    for hx in 0..h {
                        let (x, y) = ((bx * h + hx) * 8, (by * v + vy) * 8);
                        // The first component has the size of the picture.
                        if c == 0 && (x >= width || y >= height) {
                            encoder.pad(c);
                        } else {
                            let block = edge_block(&row, stride, heights[c], x, y);
                            encoder.transform(c, &block);
                        }
                    }
                }
            }
        }
    }
    encoder.finish(12)
}

const FDCT12_CONST_BITS: i32 = 13;
const FDCT12_PASS1_BITS: i32 = 1;
const FDCT12_FIX_0_298631336: i32 = 2446;
const FDCT12_FIX_0_390180644: i32 = 3196;
const FDCT12_FIX_0_541196100: i32 = 4433;
const FDCT12_FIX_0_765366865: i32 = 6270;
const FDCT12_FIX_0_899976223: i32 = 7373;
const FDCT12_FIX_1_175875602: i32 = 9633;
const FDCT12_FIX_1_501321110: i32 = 12299;
const FDCT12_FIX_1_847759065: i32 = 15137;
const FDCT12_FIX_1_961570560: i32 = 16069;
const FDCT12_FIX_2_053119869: i32 = 16819;
const FDCT12_FIX_2_562915447: i32 = 20995;
const FDCT12_FIX_3_072711026: i32 = 25172;

#[inline(always)]
fn descale(x: i32, n: i32) -> i32 {
    (x + (1 << (n - 1))) >> n
}

/// Forward DCT for 12-bit samples (PASS1_BITS=1 to prevent i32 overflow).
fn fdct_12bit(input: &[i16; 64], output: &mut [i32; 64]) {
    let mut workspace: [i32; 64] = [0i32; 64];
    for i in 0..64 {
        workspace[i] = input[i] as i32;
    }
    for row in 0..8 {
        let b: usize = row * 8;
        let tmp0 = workspace[b] + workspace[b + 7];
        let tmp7 = workspace[b] - workspace[b + 7];
        let tmp1 = workspace[b + 1] + workspace[b + 6];
        let tmp6 = workspace[b + 1] - workspace[b + 6];
        let tmp2 = workspace[b + 2] + workspace[b + 5];
        let tmp5 = workspace[b + 2] - workspace[b + 5];
        let tmp3 = workspace[b + 3] + workspace[b + 4];
        let tmp4 = workspace[b + 3] - workspace[b + 4];
        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        workspace[b] = (tmp10 + tmp11) << FDCT12_PASS1_BITS;
        workspace[b + 4] = (tmp10 - tmp11) << FDCT12_PASS1_BITS;
        let z1 = (tmp12 + tmp13) * FDCT12_FIX_0_541196100;
        workspace[b + 2] = descale(
            z1 + tmp13 * FDCT12_FIX_0_765366865,
            FDCT12_CONST_BITS - FDCT12_PASS1_BITS,
        );
        workspace[b + 6] = descale(
            z1 + tmp12 * (-FDCT12_FIX_1_847759065),
            FDCT12_CONST_BITS - FDCT12_PASS1_BITS,
        );
        let z1 = tmp4 + tmp7;
        let z2 = tmp5 + tmp6;
        let z3 = tmp4 + tmp6;
        let z4 = tmp5 + tmp7;
        let z5 = (z3 + z4) * FDCT12_FIX_1_175875602;
        let tmp4 = tmp4 * FDCT12_FIX_0_298631336;
        let tmp5 = tmp5 * FDCT12_FIX_2_053119869;
        let tmp6 = tmp6 * FDCT12_FIX_3_072711026;
        let tmp7 = tmp7 * FDCT12_FIX_1_501321110;
        let z1 = z1 * (-FDCT12_FIX_0_899976223);
        let z2 = z2 * (-FDCT12_FIX_2_562915447);
        let z3 = z3 * (-FDCT12_FIX_1_961570560) + z5;
        let z4 = z4 * (-FDCT12_FIX_0_390180644) + z5;
        workspace[b + 7] = descale(tmp4 + z1 + z3, FDCT12_CONST_BITS - FDCT12_PASS1_BITS);
        workspace[b + 5] = descale(tmp5 + z2 + z4, FDCT12_CONST_BITS - FDCT12_PASS1_BITS);
        workspace[b + 3] = descale(tmp6 + z2 + z3, FDCT12_CONST_BITS - FDCT12_PASS1_BITS);
        workspace[b + 1] = descale(tmp7 + z1 + z4, FDCT12_CONST_BITS - FDCT12_PASS1_BITS);
    }
    // Column pass: use i64 throughout to prevent i32 overflow in debug builds.
    // Post-row-pass workspace values can produce products exceeding i32 range.
    for col in 0..8 {
        let tmp0 = workspace[col] as i64 + workspace[col + 56] as i64;
        let tmp7 = workspace[col] as i64 - workspace[col + 56] as i64;
        let tmp1 = workspace[col + 8] as i64 + workspace[col + 48] as i64;
        let tmp6 = workspace[col + 8] as i64 - workspace[col + 48] as i64;
        let tmp2 = workspace[col + 16] as i64 + workspace[col + 40] as i64;
        let tmp5 = workspace[col + 16] as i64 - workspace[col + 40] as i64;
        let tmp3 = workspace[col + 24] as i64 + workspace[col + 32] as i64;
        let tmp4 = workspace[col + 24] as i64 - workspace[col + 32] as i64;
        let tmp10 = tmp0 + tmp3;
        let tmp13 = tmp0 - tmp3;
        let tmp11 = tmp1 + tmp2;
        let tmp12 = tmp1 - tmp2;
        output[col] = descale((tmp10 + tmp11) as i32, FDCT12_PASS1_BITS);
        output[col + 32] = descale((tmp10 - tmp11) as i32, FDCT12_PASS1_BITS);
        let z1 = (tmp12 + tmp13) * FDCT12_FIX_0_541196100 as i64;
        output[col + 16] = descale(
            (z1 + tmp13 * FDCT12_FIX_0_765366865 as i64) as i32,
            FDCT12_CONST_BITS + FDCT12_PASS1_BITS,
        );
        output[col + 48] = descale(
            (z1 - tmp12 * FDCT12_FIX_1_847759065 as i64) as i32,
            FDCT12_CONST_BITS + FDCT12_PASS1_BITS,
        );
        let z1 = tmp4 + tmp7;
        let z2 = tmp5 + tmp6;
        let z3 = tmp4 + tmp6;
        let z4 = tmp5 + tmp7;
        let z5 = (z3 + z4) * FDCT12_FIX_1_175875602 as i64;
        let tmp4 = tmp4 * FDCT12_FIX_0_298631336 as i64;
        let tmp5 = tmp5 * FDCT12_FIX_2_053119869 as i64;
        let tmp6 = tmp6 * FDCT12_FIX_3_072711026 as i64;
        let tmp7 = tmp7 * FDCT12_FIX_1_501321110 as i64;
        let z1 = z1 * -(FDCT12_FIX_0_899976223 as i64);
        let z2 = z2 * -(FDCT12_FIX_2_562915447 as i64);
        let z3 = z3 * -(FDCT12_FIX_1_961570560 as i64) + z5;
        let z4 = z4 * -(FDCT12_FIX_0_390180644 as i64) + z5;
        output[col + 56] = descale(
            (tmp4 + z1 + z3) as i32,
            FDCT12_CONST_BITS + FDCT12_PASS1_BITS,
        );
        output[col + 40] = descale(
            (tmp5 + z2 + z4) as i32,
            FDCT12_CONST_BITS + FDCT12_PASS1_BITS,
        );
        output[col + 24] = descale(
            (tmp6 + z2 + z3) as i32,
            FDCT12_CONST_BITS + FDCT12_PASS1_BITS,
        );
        output[col + 8] = descale(
            (tmp7 + z1 + z4) as i32,
            FDCT12_CONST_BITS + FDCT12_PASS1_BITS,
        );
    }
}

fn scale_quant_for_fdct(table: &[u16; 64]) -> [u16; 64] {
    let mut r = [0u16; 64];
    for i in 0..64 {
        r[i] = (table[i] as u32 * 8).min(65535) as u16;
    }
    r
}

fn write_sof_precision(
    buf: &mut Vec<u8>,
    width: u16,
    height: u16,
    precision: u8,
    components: &[(u8, u8, u8, u8)],
) {
    buf.push(0xFF);
    // Baseline SOF0 is restricted to 8-bit samples. Extended sequential
    // DCT (SOF1) is required for 9- through 12-bit precision.
    buf.push(if precision > 8 { 0xC1 } else { 0xC0 });
    let length: u16 = 2 + 1 + 2 + 2 + 1 + (components.len() as u16 * 3);
    buf.extend_from_slice(&length.to_be_bytes());
    buf.push(precision);
    buf.extend_from_slice(&height.to_be_bytes());
    buf.extend_from_slice(&width.to_be_bytes());
    buf.push(components.len() as u8);
    for &(id, h, v, qt) in components {
        buf.push(id);
        buf.push((h << 4) | v);
        buf.push(qt);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 63 category-one coefficients per block in each of two 4:4:4
    /// chroma planes. Either plane fits u32, but the pair does not.
    #[test]
    fn shared_chroma_symbols_are_counted_across_the_full_frame() {
        let mut encoder = Encoder::new(8, 8, true, 100, Subsampling::S444).unwrap();
        let blocks = 8192u32 * 8192;
        for component in 1..=2 {
            encoder.hist[component].ac[1] = (blocks - 1) * 63;
            encoder.store(component, [1; 64]);
        }
        let chroma = Codes::new(&encoder.hist[1], Some(&encoder.hist[2]));
        assert_eq!(chroma.ac.symbols, [1]);
        // A one-bit Huffman code and one magnitude bit per symbol.
        assert_eq!(chroma.ac.entropy_bits, u64::from(blocks) * 2 * 63 * 2);
    }

    #[test]
    fn wide_quantization_matches_division_at_rounding_boundaries() {
        for quality in 1..=100 {
            if cfg!(miri) && !matches!(quality, 1 | 83 | 100) {
                continue;
            }
            for table in [
                &tables::STD_LUMINANCE_QUANT_TABLE,
                &tables::STD_CHROMINANCE_QUANT_TABLE,
            ] {
                let quant = tables::quality_scale_quant_table_ext(table, quality, false);
                let divisors = scale_quant_for_fdct(&quant);
                let plan = Quantizer::new(&quant);
                for multiple in [0, 1, 3, 17, 161] {
                    for delta in [-1, 0, 1] {
                        for sign in [-1, 1] {
                            let values = divisors.map(|q| {
                                sign * (i32::from(q) * multiple + i32::from(q / 2) + delta)
                            });
                            let mut expected = [0; 64];
                            crate::encode::quant::quantize_block(&values, &divisors, &mut expected);
                            assert_eq!(plan.apply(&values), expected);
                        }
                    }
                }
                let values = core::array::from_fn(|i| (i as i32 - 32) * 4096);
                let mut expected = [0; 64];
                crate::encode::quant::quantize_block(&values, &divisors, &mut expected);
                assert_eq!(plan.apply(&values), expected);
            }
        }
    }
}

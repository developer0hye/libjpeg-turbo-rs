use super::block_dct::{BlockDct, Plane};
use super::mcu::{frame_components, McuScan, ScanCoder, SymbolCounter};
use super::{
    build_huff_table, checked_span, compress_cmyk, convert_to_ycbcr_padded, format,
    fullsize_smooth_plane, h2v2_smooth_downsample_plane, marker_writer, tables, vec, BitWriter,
    CompressParams, DctMethod, ImageLayout, JpegError, PixelFormat, ResolvedHuffman, Result,
    Subsampling, ToString, Vec,
};
use crate::encode::huffman_encode::HuffTable;

/// Compress with optimized Huffman tables (2-pass encoding).
///
/// Pass 1: FDCT + quantize all blocks, gather symbol frequencies.
/// Two-pass optimized-Huffman encode: pass 1 gathers symbol statistics, pass 2
/// generates optimal tables and encodes with them. Produces smaller output
/// than `compress()` at the cost of an extra pass.
///
/// Public shim over [`compress_optimized_with_params`].
#[allow(clippy::too_many_arguments)]
pub fn compress_optimized(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    quality: u8,
    subsampling: Subsampling,
    smoothing_factor: u8,
    dct_method: DctMethod,
    restart_interval: u16,
) -> Result<Vec<u8>> {
    compress_optimized_with_params(
        &CompressParams::new(pixels, width, height, pixel_format, quality, subsampling)
            .dct_method(dct_method)
            .restart_interval(restart_interval)
            .smoothing_factor(smoothing_factor)
            .optimize_huffman(true),
    )
}

/// Two-pass encoding for optimized Huffman coding or full-plane smoothing.
/// CMYK has a separate implementation. When optimization is enabled, the
/// symbol histogram takes precedence over custom tables, as in libjpeg.
/// Smoothing alone uses the caller's tables or the Annex K defaults.
pub fn compress_optimized_with_params(params: &CompressParams<'_>) -> Result<Vec<u8>> {
    let CompressParams {
        pixels,
        width,
        height,
        pixel_format,
        quality,
        subsampling,
        dct_method,
        restart_interval,
        custom_quant,
        custom_dc_huffman,
        custom_ac_huffman,
        optimize_huffman,
        smoothing_factor,
    } = *params;
    // Validate inputs
    if width == 0 || height == 0 {
        return Err(JpegError::CorruptData(
            "image dimensions must be non-zero".to_string(),
        ));
    }
    if width > 65535 || height > 65535 {
        return Err(JpegError::CorruptData(format!(
            "JPEG dimensions must be <= 65535, got {}x{}",
            width, height
        )));
    }

    let bpp = pixel_format.bytes_per_pixel();
    let expected_size: usize =
        ImageLayout::packed(width, height, bpp, "optimized encode input")?.total_bytes();
    if pixels.len() < expected_size {
        return Err(JpegError::BufferTooSmall {
            need: expected_size,
            got: pixels.len(),
        });
    }

    // CMYK owns its own two-pass mode (#313). Neither `optimize_coding` nor
    // `smoothing_factor` is colorspace-gated in C — `jcmaster.c` and
    // `jcsample.c` both work per component — so rejecting four-component input
    // here made two builder options fail outright on it.
    if pixel_format == PixelFormat::Cmyk {
        return compress_cmyk(params);
    }

    let is_grayscale = pixel_format == PixelFormat::Grayscale;

    // Generate quantization tables.
    let luma_quant: [u16; 64] = match custom_quant.and_then(|tables| tables[0]) {
        Some(table) => table,
        None => tables::quality_scale_quant_table(&tables::STD_LUMINANCE_QUANT_TABLE, quality),
    };
    let chroma_quant: [u16; 64] = match custom_quant.and_then(|tables| tables[1]) {
        Some(table) => table,
        None => tables::quality_scale_quant_table(&tables::STD_CHROMINANCE_QUANT_TABLE, quality),
    };

    // SIMD dispatch, for both color conversion and the transform.
    let enc_simd = crate::simd::detect_encoder();
    let luma_dct: BlockDct = BlockDct::new(&enc_simd, dct_method, &luma_quant);
    let chroma_dct: BlockDct = BlockDct::new(&enc_simd, dct_method, &chroma_quant);

    // The sampling factors of the first component, whose blocks tile the MCU.
    // The others have one block in it.
    let (h, v): (usize, usize) = if is_grayscale {
        (1, 1)
    } else {
        let (h, v) = subsampling.sampling_factors();
        (h.into(), v.into())
    };
    let (mcu_w, mcu_h): (usize, usize) = (8 * h, 8 * v);
    let mcus_x = width.div_ceil(mcu_w);
    let mcus_y = height.div_ceil(mcu_h);
    let padded_w: usize = mcus_x * mcu_w;
    let padded_h: usize = mcus_y * mcu_h;

    // Color convert with MCU-aligned padding (matches C expand_right_edge)
    let (y_plane, cb_plane, cr_plane) = convert_to_ycbcr_padded(
        pixels,
        width,
        height,
        padded_w,
        padded_h,
        pixel_format,
        enc_simd.rgb_to_ycbcr_row,
        v,
    )?;

    // Apply smoothing to component planes when smoothing_factor > 0.
    //
    // C selects `fullsize_smooth_downsample` for every component sampled at
    // the maximum factors (`jcsample.c:506-513`), which for a single-component
    // image is the grayscale plane itself — `cjpeg -grayscale -smooth 50`
    // demonstrably differs from `-smooth 0`. Excluding grayscale here made
    // `Encoder::smoothing_factor` a silent no-op for it (#327).
    let y_plane: Vec<u8> = if smoothing_factor > 0 {
        fullsize_smooth_plane(&y_plane, padded_w, padded_h, smoothing_factor)
    } else {
        y_plane
    };
    let use_smooth_chroma: bool =
        smoothing_factor > 0 && !is_grayscale && subsampling == Subsampling::S420;
    let cb_smooth: Vec<u8>;
    let cr_smooth: Vec<u8>;
    if use_smooth_chroma {
        cb_smooth = h2v2_smooth_downsample_plane(&cb_plane, padded_w, padded_h, smoothing_factor);
        cr_smooth = h2v2_smooth_downsample_plane(&cr_plane, padded_w, padded_h, smoothing_factor);
    } else {
        cb_smooth = Vec::new();
        cr_smooth = Vec::new();
    }

    // The planes hold whole MCUs, but C codes the luma blocks beyond the
    // picture as dummies (`jccoefct.c`), so the components have its real size.
    let mut components = frame_components(
        &luma_dct,
        (!is_grayscale).then_some(&chroma_dct),
        (h, v),
        (width, height),
    );
    let planes: [Plane; 3] = if use_smooth_chroma {
        // The filter has halved the chroma planes already.
        for component in &mut components[1..] {
            component.step = (1, 1);
        }
        [
            Plane::whole(&y_plane, padded_w, padded_h),
            Plane::whole(&cb_smooth, padded_w / 2, padded_h / 2),
            Plane::whole(&cr_smooth, padded_w / 2, padded_h / 2),
        ]
    } else {
        [&y_plane, &cb_plane, &cr_plane].map(|samples| Plane::whole(samples, padded_w, padded_h))
    };
    let mut scan: McuScan = McuScan::new(components, mcus_x);

    // === Pass 1: FDCT + quantize all blocks, gather symbol frequencies ===
    use crate::encode::huff_opt;

    // Pass 2 consumes the complete MCU grid, including dummy luma blocks.
    let block_count = checked_span(
        &[mcus_x, mcus_y, scan.blocks_per_mcu],
        "optimized coefficients",
    )?;
    let mut all_blocks: Vec<[i16; 64]> =
        crate::common::try_alloc::try_with_capacity(block_count, "optimized coefficients")?;
    // The counter resets its DC predictors at restart boundaries, as pass 2
    // does, or the tables would diverge from cjpeg's whenever `-r N` is set.
    let mut counter: SymbolCounter = SymbolCounter::new(
        if is_grayscale { vec![0] } else { vec![0, 1, 1] },
        restart_interval,
    );
    for row in 0..mcus_y {
        for mcus in scan.pieces() {
            let count: usize = mcus.len();
            let done: usize = all_blocks.len();
            all_blocks.resize(done + count * scan.blocks_per_mcu, [0; 64]);
            let blocks: &mut [[i16; 64]] = &mut all_blocks[done..];
            scan.transform(&planes, row, mcus, blocks);
            counter.add(&scan, blocks, count);
        }
    }
    let no_symbols: [[u32; 257]; 2] = [[0; 257]; 2];
    let [dc_luma_freq, ac_luma_freq] = &counter.counts[0];
    let [dc_chroma_freq, ac_chroma_freq] = counter.counts.get(1).unwrap_or(&no_symbols);

    // Huffman tables: derived from the gathered statistics when optimization
    // was asked for, otherwise the caller's custom tables (or Annex K).
    //
    // Reaching this function does not by itself imply optimization — a
    // `smoothing_factor` alone routes here too, because smoothing needs the
    // full-plane buffering this path provides. Unconditionally deriving
    // optimal tables would then silently override custom Huffman tables that
    // the caller supplied alongside smoothing (#322).
    let resolved: ResolvedHuffman = if optimize_huffman {
        let (dc_luma_bits, dc_luma_values) = huff_opt::gen_optimal_table(dc_luma_freq);
        let (ac_luma_bits, ac_luma_values) = huff_opt::gen_optimal_table(ac_luma_freq);
        let (dc_chroma_bits, dc_chroma_values) = huff_opt::gen_optimal_table(dc_chroma_freq);
        let (ac_chroma_bits, ac_chroma_values) = huff_opt::gen_optimal_table(ac_chroma_freq);
        ResolvedHuffman {
            dc_luma: build_huff_table(&dc_luma_bits, &dc_luma_values),
            ac_luma: build_huff_table(&ac_luma_bits, &ac_luma_values),
            dc_chroma: build_huff_table(&dc_chroma_bits, &dc_chroma_values),
            ac_chroma: build_huff_table(&ac_chroma_bits, &ac_chroma_values),
            dc_luma_bits,
            dc_luma_values,
            ac_luma_bits,
            ac_luma_values,
            dc_chroma_bits,
            dc_chroma_values,
            ac_chroma_bits,
            ac_chroma_values,
        }
    } else {
        ResolvedHuffman::resolve(custom_dc_huffman, custom_ac_huffman)
    };
    let ResolvedHuffman {
        dc_luma: dc_luma_table,
        ac_luma: ac_luma_table,
        dc_chroma: dc_chroma_table,
        ac_chroma: ac_chroma_table,
        dc_luma_bits,
        dc_luma_values,
        ac_luma_bits,
        ac_luma_values,
        dc_chroma_bits,
        dc_chroma_values,
        ac_chroma_bits,
        ac_chroma_values,
    } = resolved;

    debug_assert_eq!(all_blocks.len(), block_count);
    // The histogram already includes DC resets at restart boundaries.
    // Use its exact bit count before stuffing instead of reserving two
    // bytes per pixel. Allow one padding byte and two marker bytes per
    // restart plus 1/16 slack for stuffing. The writer can still grow.
    let bits = entropy_bits(dc_luma_freq, &dc_luma_table)
        + entropy_bits(ac_luma_freq, &ac_luma_table)
        + entropy_bits(dc_chroma_freq, &dc_chroma_table)
        + entropy_bits(ac_chroma_freq, &ac_chroma_table);
    let bytes = bits.div_ceil(8);
    let restarts = (mcus_x as u64 * mcus_y as u64 - 1)
        .checked_div(u64::from(restart_interval))
        .unwrap_or(0);
    // Leave 512 bytes for the writer's per-block reserve and 512 for
    // fixed headers (including two wide DQTs). Budget for all four DHT
    // symbol lists even though grayscale writes only two. Smoothing
    // without optimization can use larger tables.
    let symbols: u64 = [
        &dc_luma_bits,
        &ac_luma_bits,
        &dc_chroma_bits,
        &ac_chroma_bits,
    ]
    .into_iter()
    .flat_map(|counts| &counts[1..])
    .map(|&n| u64::from(n))
    .sum();
    let estimate = bytes + bytes / 16 + restarts * 3 + 1024 + symbols;
    let capacity = usize::try_from(estimate).map_err(|_| JpegError::LimitExceeded {
        what: "two-pass encode output",
        actual: estimate,
        limit: isize::MAX as u64,
    })?;
    let mut output =
        crate::common::try_alloc::try_reserved_vec(capacity, "two-pass encode output")?;

    marker_writer::write_soi(&mut output);
    marker_writer::write_app0_jfif(&mut output);

    // Quantization tables
    marker_writer::write_dqt(&mut output, 0, &luma_quant);
    if !is_grayscale {
        marker_writer::write_dqt(&mut output, 1, &chroma_quant);
    }

    // Frame header
    if is_grayscale {
        let write_frame_header = marker_writer::sequential_frame_header(&[&luma_quant]);
        let components = [(1, 1, 1, 0)];
        write_frame_header(&mut output, width as u16, height as u16, &components);
    } else {
        let write_frame_header =
            marker_writer::sequential_frame_header(&[&luma_quant, &chroma_quant]);
        let components = [(1, h as u8, v as u8, 0), (2, 1, 1, 1), (3, 1, 1, 1)];
        write_frame_header(&mut output, width as u16, height as u16, &components);
    }

    // Write the selected Huffman tables.
    marker_writer::write_dht(&mut output, 0, 0, &dc_luma_bits, &dc_luma_values);
    marker_writer::write_dht(&mut output, 1, 0, &ac_luma_bits, &ac_luma_values);
    if !is_grayscale {
        marker_writer::write_dht(&mut output, 0, 1, &dc_chroma_bits, &dc_chroma_values);
        marker_writer::write_dht(&mut output, 1, 1, &ac_chroma_bits, &ac_chroma_values);
    }

    // DRI marker — emitted from `write_scan_header` in C
    // (jcmarker.c::emit_dri), i.e. right before SOS in the only scan.
    if restart_interval > 0 {
        marker_writer::write_dri(&mut output, restart_interval);
    }

    // Scan header
    if is_grayscale {
        let scan_components = [(1, 0, 0)];
        marker_writer::write_sos(&mut output, &scan_components);
    } else {
        let scan_components = [(1, 0, 0), (2, 1, 1), (3, 1, 1)];
        marker_writer::write_sos(&mut output, &scan_components);
    }

    // === Pass 2: Append the scan to the final JPEG buffer ===
    let mut bit_writer = BitWriter::from_prefix(output);
    let mut tables: Vec<[&HuffTable; 2]> = vec![[&dc_luma_table, &ac_luma_table]];
    if !is_grayscale {
        tables.extend([[&dc_chroma_table, &ac_chroma_table]; 2]);
    }
    let mut coder: ScanCoder = ScanCoder::new(tables, restart_interval);
    let mut rest: &[[i16; 64]] = &all_blocks;
    for _ in 0..mcus_y {
        for mcus in scan.pieces() {
            let (blocks, others) = rest.split_at(mcus.len() * scan.blocks_per_mcu);
            coder.code(&mut bit_writer, &scan, blocks, mcus.len());
            rest = others;
        }
    }

    let mut output = bit_writer.into_vec();
    marker_writer::write_eoi(&mut output);

    Ok(output)
}

/// The low nibble gives the magnitude length for AC run/size symbols
/// (including EOB and ZRL), and the category for sequential DC. Ignore
/// the optimizer's pseudo-symbol at 256. Even four tables of u32::MAX
/// counts with 16-bit prefixes and 15 magnitude bits fit in u64.
fn entropy_bits(frequencies: &[u32; 257], table: &HuffTable) -> u64 {
    frequencies
        .iter()
        .zip(&table.ehufsi)
        .enumerate()
        .map(|(symbol, (&count, &len))| u64::from(count) * (u64::from(len) + (symbol & 15) as u64))
        .sum()
}

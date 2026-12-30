#[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))]
use super::batched::BatchedScan;
use super::block_dct::{BlockDct, Plane};
use super::grayscale::{for_each_grayscale_run, MAX_RUN};
use super::mcu::{frame_components, McuScan, ScanCoder, ScanComponent, SymbolCounter};
use super::{
    build_huff_table, compress_optimized_with_params, convert_to_ycbcr, format,
    fullsize_smooth_plane, h2v2_smooth_downsample_plane, marker_writer, pad_plane_to_mcu_grid,
    select_color_row, tables, vec, BitWriter, ColorConvertRowFn, CompressParams, DctMethod,
    HuffTable, HuffmanTableDef, ImageLayout, JpegError, PixelFormat, ResolvedHuffman, Result,
    Subsampling, ToString, Vec,
};

#[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))]
use crate::encode::huffman_batch::BatchTables;

/// Single-pass baseline encode — the one implementation behind `compress`,
/// `compress_with_restart`, `compress_custom_quant` and
/// `compress_custom_huffman`.
///
/// Two-pass optimized-Huffman encoding (`compress_optimized`) is a genuinely
/// different algorithm and still lives separately.
pub fn compress_with_params(params: &CompressParams<'_>) -> Result<Vec<u8>> {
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

    // Two-pass optimized Huffman, and smoothing, both need full-plane
    // buffering, so they live in the other implementation. Dispatching here
    // rather than in every caller is what stops the two from masking each
    // other's options (#322).
    if optimize_huffman || smoothing_factor > 0 {
        return compress_optimized_with_params(params);
    }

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
        ImageLayout::packed(width, height, bpp, "baseline encode input")?.total_bytes();
    if pixels.len() < expected_size {
        return Err(JpegError::BufferTooSmall {
            need: expected_size,
            got: pixels.len(),
        });
    }

    // CMYK: four-component direct-planar path, no color conversion. It still
    // consumes the complete params value so every option remains composable
    // (#313).
    if pixel_format == PixelFormat::Cmyk {
        return compress_cmyk(params);
    }

    let is_grayscale = pixel_format == PixelFormat::Grayscale;

    // Quantization tables: a custom slot wins, otherwise scale Annex K by quality.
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

    // Huffman tables: custom slots win, otherwise Annex K. Destructured so the
    // encoding tables keep the names the MCU loops already use, and so the
    // bits/values that go into the DHT markers travel with them.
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
    } = ResolvedHuffman::resolve(custom_dc_huffman, custom_ac_huffman);

    // The sampling factors of the first component, whose blocks tile the MCU.
    // The others have one block in it.
    let (h, v): (usize, usize) = if is_grayscale {
        (1, 1)
    } else {
        let (h, v) = subsampling.sampling_factors();
        (h.into(), v.into())
    };
    let (mcu_w, mcu_h): (usize, usize) = (8 * h, 8 * v);
    let mcus_x: usize = width.div_ceil(mcu_w);
    let mcus_y: usize = height.div_ceil(mcu_h);

    // Entropy encode all MCUs
    let mut bit_writer = BitWriter::for_frame(width, height);
    let luma_tables: [&HuffTable; 2] = [&dc_luma_table, &ac_luma_table];
    let chroma_tables: [&HuffTable; 2] = [&dc_chroma_table, &ac_chroma_table];

    // Select format-specific color conversion function + BPP for the fast path.
    let fused_color_fn: Option<(ColorConvertRowFn, usize)> =
        select_color_row(pixel_format, &enc_simd)
            .map(|convert| (convert, pixel_format.bytes_per_pixel()));

    // Single-pass fused approach: convert MCU rows on-the-fly instead
    // of pre-allocating full-size planes. Keeps data in L1/L2 cache between
    // color conversion and encoding.
    if is_grayscale {
        // After the first constant block in a run, the DC difference is zero
        // and the only AC symbol is EOB. Caller-supplied tables retain the
        // ordinary block path, including its handling of nonstandard entries.
        let repeat_code = (u32::from(dc_luma_table.ehufco[0]) << ac_luma_table.ehufsi[0])
            | u32::from(ac_luma_table.ehufco[0]);
        let repeat_bits = dc_luma_table.ehufsi[0] + ac_luma_table.ehufsi[0];
        let standard_tables =
            custom_quant.is_none() && custom_dc_huffman.is_none() && custom_ac_huffman.is_none();
        let plane: Plane = Plane::whole(pixels, width, height);
        let scan: McuScan = McuScan::new(
            frame_components(&luma_dct, None, (h, v), (width, height)),
            mcus_x,
        );
        let mut coder: ScanCoder = ScanCoder::new(vec![luma_tables], restart_interval);
        let mut staging: [[i16; 64]; MAX_RUN] = [[0; 64]; MAX_RUN];
        for_each_grayscale_run(
            pixels,
            width,
            height,
            restart_interval,
            standard_tables,
            |x, y, count, is_constant| {
                let transformed: usize = if is_constant { 1 } else { count };
                let blocks: &mut [[i16; 64]] = &mut staging[..transformed];
                luma_dct.row(plane, (1, 1), x, y, blocks);
                coder.code(&mut bit_writer, &scan, blocks, transformed);
                if is_constant {
                    coder.start_mcus(&mut bit_writer, count as u32 - 1);
                    for _ in 1..count {
                        bit_writer.put_bits(repeat_code, repeat_bits);
                    }
                }
            },
        );
    } else if let Some((color_convert_fn, bpp)) = fused_color_fn {
        // Pad buffer width to MCU-aligned, matching C libjpeg-turbo's behavior.
        // C allocates coefficient buffers padded to MCU boundaries and pads input
        // with expand_right_edge up to width_in_blocks * DCTSIZE per component.
        // Blocks beyond width_in_blocks are left as zeros in C (never FDCT'd).
        let padded_w: usize = mcus_x * mcu_w;
        let padded_h: usize = mcu_h;
        let row_buf_size: usize = padded_w * padded_h;
        // At least as many samples as a line can lack.
        const PADDING: usize = 32;
        let mut y_buf: Vec<u8> = vec![0u8; row_buf_size + PADDING];
        let mut cb_buf: Vec<u8> = vec![0u8; row_buf_size + PADDING];
        let mut cr_buf: Vec<u8> = vec![0u8; row_buf_size + PADDING];

        let mut scan: McuScan = McuScan::new(
            frame_components(&luma_dct, Some(&chroma_dct), (h, v), (width, height)),
            mcus_x,
        );
        // Codes many blocks at a time, where the build has kernels for that.
        #[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))]
        let mut batched: Option<BatchedScan> = BatchedScan::new(
            || {
                if custom_dc_huffman.is_none() && custom_ac_huffman.is_none() {
                    return BatchTables::Standard;
                }
                BatchTables::custom(
                    [&dc_luma_table, &dc_chroma_table],
                    [&ac_luma_table, &ac_chroma_table],
                )
            },
            dct_method,
            [&luma_dct, &chroma_dct],
            restart_interval,
            crate::simd::scalar_requested(),
        );
        let mut coder: ScanCoder = ScanCoder::new(
            vec![luma_tables, chroma_tables, chroma_tables],
            restart_interval,
        );
        #[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))]
        let needs_staging: bool = batched.as_ref().is_none_or(BatchedScan::needs_staging);
        #[cfg(not(all(target_arch = "aarch64", target_endian = "little", feature = "simd")))]
        let needs_staging: bool = true;
        let mut staging: Vec<[i16; 64]> = if needs_staging {
            scan.staging()
        } else {
            Vec::new()
        };

        for mcu_row in 0..mcus_y {
            let y0: usize = mcu_row * mcu_h;
            let rows_available: usize = (height - y0).min(mcu_h);

            // Convert this MCU row's pixel data to YCbCr
            for row in 0..rows_available {
                let src_row: usize = y0 + row;
                let src_offset: usize = src_row * width * bpp;
                let dst_offset: usize = row * padded_w;
                color_convert_fn(
                    &pixels[src_offset..src_offset + width * bpp],
                    &mut y_buf[dst_offset..dst_offset + width],
                    &mut cb_buf[dst_offset..dst_offset + width],
                    &mut cr_buf[dst_offset..dst_offset + width],
                    width,
                );
                // Pad right edge by replicating last pixel to MCU-aligned width,
                // matching C libjpeg-turbo's expand_right_edge behavior. The
                // fixed length saves a loop. What goes beyond the padded line
                // is the start of the next one, which is written after this.
                if width < padded_w {
                    let end: usize = dst_offset + width;
                    for plane in [&mut y_buf, &mut cb_buf, &mut cr_buf] {
                        let last: u8 = plane[end - 1];
                        plane[end..end + PADDING].fill(last);
                    }
                }
            }
            // Pad remaining rows to match C libjpeg-turbo's behavior:
            // Y component: replicate last real row (jccoefct.c expand_bottom_edge)
            // Cb/Cr components: replicate last complete row group so that chroma
            // downsampling produces the same result as C's two-phase approach
            // (jcprepct.c pads to row group, downsamples, then replicates the
            // downsampled output in jccoefct.c).
            let last_row_offset: usize = (rows_available - 1) * padded_w;

            // Y: simple last-row replication (matches C's luma behavior)
            for row in rows_available..padded_h {
                let dst_offset: usize = row * padded_w;
                y_buf.copy_within(last_row_offset..last_row_offset + padded_w, dst_offset);
            }

            // Cb/Cr: row-group replication for correct chroma downsampling
            let row_group_end: usize = rows_available.div_ceil(v).min(padded_h / v) * v;

            // Phase 1: complete the last row group (replicate last real row)
            for row in rows_available..row_group_end.min(padded_h) {
                let dst_offset: usize = row * padded_w;
                cb_buf.copy_within(last_row_offset..last_row_offset + padded_w, dst_offset);
                cr_buf.copy_within(last_row_offset..last_row_offset + padded_w, dst_offset);
            }

            // Phase 2: replicate the last complete row group
            if row_group_end < padded_h {
                let group_start: usize = row_group_end - v;
                for row in row_group_end..padded_h {
                    let src_row: usize = group_start + (row - row_group_end) % v;
                    let dst_offset: usize = row * padded_w;
                    let src_offset: usize = src_row * padded_w;
                    cb_buf.copy_within(src_offset..src_offset + padded_w, dst_offset);
                    cr_buf.copy_within(src_offset..src_offset + padded_w, dst_offset);
                }
            }

            let planes: [Plane; 3] = [&y_buf, &cb_buf, &cr_buf].map(|buffer| Plane {
                samples: &buffer[..row_buf_size],
                width: padded_w,
                height: padded_h,
                top: y0,
            });
            for mcus in scan.pieces() {
                #[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))]
                if let Some(batched) = &mut batched {
                    let staging: &mut [[i16; 64]] = &mut staging;
                    batched.code(&mut bit_writer, &mut scan, &planes, mcu_row, mcus, staging);
                    continue;
                }
                let count: usize = mcus.len();
                let blocks: &mut [[i16; 64]] = &mut staging[..count * scan.blocks_per_mcu];
                scan.transform(&planes, mcu_row, mcus, blocks);
                coder.code(&mut bit_writer, &scan, blocks, count);
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little", feature = "simd"))]
        if let Some(batched) = &mut batched {
            batched.flush(&mut bit_writer);
        }
    } else {
        // Fallback: full-plane conversion for the remaining color formats.
        let (y_plane, cb_plane, cr_plane) = convert_to_ycbcr(
            pixels,
            width,
            height,
            pixel_format,
            enc_simd.rgb_to_ycbcr_row,
        )?;

        // Pad all planes to whole MCUs. Within the blocks that hold samples this
        // is what C libjpeg-turbo's expand_right_edge does. Blocks wholly
        // outside the picture do not match: C codes them without AC
        // coefficients (P4-347).
        let padded_w: usize = mcus_x * mcu_w;
        let padded_h: usize = mcus_y * mcu_h;
        let padded: [Vec<u8>; 3] =
            [(y_plane, 1), (cb_plane, v), (cr_plane, v)].map(|(plane, row_group_height)| {
                pad_plane_to_mcu_grid(&plane, width, height, padded_w, padded_h, row_group_height)
            });
        let planes: [Plane; 3] = [&padded[0], &padded[1], &padded[2]]
            .map(|samples| Plane::whole(samples, padded_w, padded_h));
        let mut scan: McuScan = McuScan::new(
            frame_components(&luma_dct, Some(&chroma_dct), (h, v), (padded_w, padded_h)),
            mcus_x,
        );
        let mut coder: ScanCoder = ScanCoder::new(
            vec![luma_tables, chroma_tables, chroma_tables],
            restart_interval,
        );
        scan.transform_picture(&planes, mcus_y, |scan, blocks, mcus| {
            coder.code(&mut bit_writer, scan, blocks, mcus)
        });
    }

    bit_writer.flush();

    // Assemble output: markers + entropy data + EOI
    let mut output = Vec::with_capacity(bit_writer.data().len() + 1024);

    marker_writer::write_soi(&mut output);
    marker_writer::write_app0_jfif(&mut output);

    // Quantization tables
    marker_writer::write_dqt(&mut output, 0, &luma_quant);
    if !is_grayscale {
        marker_writer::write_dqt(&mut output, 1, &chroma_quant);
    }

    let quant_tables: &[&[u16; 64]] = if is_grayscale {
        &[&luma_quant]
    } else {
        &[&luma_quant, &chroma_quant]
    };
    let write_frame_header = marker_writer::sequential_frame_header(quant_tables);
    if is_grayscale {
        let components = vec![(1, 1, 1, 0)];
        write_frame_header(&mut output, width as u16, height as u16, &components);
    } else {
        let (h_samp, v_samp) = subsampling.sampling_factors();
        let components = vec![
            (1, h_samp, v_samp, 0), // Y
            (2, 1, 1, 1),           // Cb
            (3, 1, 1, 1),           // Cr
        ];
        write_frame_header(&mut output, width as u16, height as u16, &components);
    }

    // Huffman tables — the same bits/values the encoding tables were built from.
    marker_writer::write_dht(&mut output, 0, 0, &dc_luma_bits, &dc_luma_values);
    marker_writer::write_dht(&mut output, 1, 0, &ac_luma_bits, &ac_luma_values);
    if !is_grayscale {
        marker_writer::write_dht(&mut output, 0, 1, &dc_chroma_bits, &dc_chroma_values);
        marker_writer::write_dht(&mut output, 1, 1, &ac_chroma_bits, &ac_chroma_values);
    }

    // Restart interval. Omitted entirely when zero, matching C.
    if restart_interval > 0 {
        marker_writer::write_dri(&mut output, restart_interval);
    }

    // Scan header
    if is_grayscale {
        let scan_components = vec![(1, 0, 0)];
        marker_writer::write_sos(&mut output, &scan_components);
    } else {
        let scan_components = vec![
            (1, 0, 0), // Y: DC table 0, AC table 0
            (2, 1, 1), // Cb: DC table 1, AC table 1
            (3, 1, 1), // Cr: DC table 1, AC table 1
        ];
        marker_writer::write_sos(&mut output, &scan_components);
    }

    // Entropy-coded data
    output.extend_from_slice(bit_writer.data());

    marker_writer::write_eoi(&mut output);

    Ok(output)
}

/// Compress raw pixel data into a JPEG byte stream.
///
/// # Arguments
/// * `pixels` - Raw pixel data in the format specified by `pixel_format`
/// * `width` - Image width in pixels
/// * `height` - Image height in pixels
/// * `pixel_format` - Pixel format of the input data
/// * `quality` - JPEG quality factor (1-100, where 100 is best quality)
/// * `subsampling` - Chroma subsampling mode
/// * `dct_method` - Forward DCT algorithm
///
/// # Returns
/// A `Vec<u8>` containing the complete JPEG file data.
pub fn compress(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    quality: u8,
    subsampling: Subsampling,
    dct_method: DctMethod,
) -> Result<Vec<u8>> {
    compress_with_params(
        &CompressParams::new(pixels, width, height, pixel_format, quality, subsampling)
            .dct_method(dct_method),
    )
}

/// Compress raw pixel data into a JPEG byte stream using user-supplied Huffman tables.
///
/// Custom DC/AC table at index 0 overrides the standard luminance Huffman table.
/// Custom DC/AC table at index 1 overrides the standard chrominance Huffman table.
/// Unset slots fall back to the standard tables from Annex K.
#[allow(clippy::too_many_arguments)]
pub fn compress_custom_huffman(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    quality: u8,
    subsampling: Subsampling,
    custom_dc: &[Option<HuffmanTableDef>; 4],
    custom_ac: &[Option<HuffmanTableDef>; 4],
) -> Result<Vec<u8>> {
    compress_with_params(
        &CompressParams::new(pixels, width, height, pixel_format, quality, subsampling)
            .custom_huffman(custom_dc, custom_ac),
    )
}

/// Compress raw pixel data into a JPEG byte stream using custom quantization tables.
///
/// When `custom_quant[0]` is `Some`, it overrides the quality-scaled luminance table.
/// When `custom_quant[1]` is `Some`, it overrides the quality-scaled chrominance table.
/// Unset slots fall back to the standard quality-scaled tables.
pub fn compress_custom_quant(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    quality: u8,
    subsampling: Subsampling,
    custom_quant: &[Option<[u16; 64]>; 4],
) -> Result<Vec<u8>> {
    compress_with_params(
        &CompressParams::new(pixels, width, height, pixel_format, quality, subsampling)
            .custom_quant(custom_quant),
    )
}

/// Compress raw pixel data into a JPEG byte stream with DRI restart markers.
///
/// `restart_interval` is the number of MCU blocks between restart markers.
/// When non-zero, a DRI marker is written in the header and RST markers
/// are inserted into the entropy-coded data at the specified interval.
#[allow(clippy::too_many_arguments)]
pub fn compress_with_restart(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    quality: u8,
    subsampling: Subsampling,
    restart_interval: u16,
    dct_method: DctMethod,
) -> Result<Vec<u8>> {
    compress_with_params(
        &CompressParams::new(pixels, width, height, pixel_format, quality, subsampling)
            .dct_method(dct_method)
            .restart_interval(restart_interval),
    )
}

/// A Huffman table in the form DHT wants it: the per-length code counts and
/// the value list, before either is turned into an encoding table.
type HuffmanTableSpec = ([u8; 17], Vec<u8>);

/// A colorspace encoded plane-by-plane with no colour conversion: CMYK
/// (`JCS_CMYK`) and RGB-direct (`JCS_RGB`).
///
/// Both write an Adobe APP14 and no JFIF, give every component the same
/// quantization and Huffman slot, and name their components with ASCII
/// initials (`jcparam.c:365-390`). They differ only in how many components
/// there are and which of them carry the sampling factors, so they share one
/// encoder rather than two copies of it — the copies are how #313's five
/// dropped options and #343's six got there in the first place.
struct DirectPlanarSpec {
    /// Component IDs in scan order: `b"RGB"` or `b"CMYK"`.
    component_ids: &'static [u8],
    /// `(h, v)` sampling factors per component, in scan order.
    sampling: Vec<(usize, usize)>,
    /// ICC profile to emit as APP2 right after the Adobe marker.
    icc_profile: Option<Vec<u8>>,
}

impl DirectPlanarSpec {
    /// TurboJPEG's CMYK layout (`turbojpeg.c:418-427`): components 0 and 3
    /// carry the sampling factors, 1 and 2 stay at 1x1.
    fn cmyk(h_samp: usize, v_samp: usize) -> Self {
        Self {
            component_ids: b"CMYK",
            sampling: vec![(h_samp, v_samp), (1, 1), (1, 1), (h_samp, v_samp)],
            icc_profile: None,
        }
    }

    /// `JCS_RGB` starts with all three components at 1x1, after which cjpeg's
    /// explicit `-sample HxV,1x1,1x1` option may raise the first component's
    /// sampling factors. `Encoder` maps that supported shape to `subsampling`.
    fn rgb_direct(subsampling: Subsampling, icc_profile: Option<&[u8]>) -> Self {
        let (h_samp, v_samp) = subsampling.sampling_factors();
        Self {
            component_ids: b"RGB",
            sampling: vec![(h_samp as usize, v_samp as usize), (1, 1), (1, 1)],
            icc_profile: icc_profile.map(<[u8]>::to_vec),
        }
    }

    fn components(&self) -> usize {
        self.component_ids.len()
    }

    fn max_sampling(&self) -> (usize, usize) {
        self.sampling
            .iter()
            .fold((1, 1), |(h, v), &(ch, cv)| (h.max(ch), v.max(cv)))
    }

    /// How far component `index` is downsampled from the maximum, as the
    /// `(h, v)` factor the block-gather helpers take.
    fn downsample_factor(&self, index: usize) -> (usize, usize) {
        let (max_h, max_v) = self.max_sampling();
        let (h, v) = self.sampling[index];
        (max_h / h, max_v / v)
    }
}

/// Compress CMYK pixel data as a 4-component JPEG with Adobe APP14 marker.
///
/// Honors `subsampling` by writing the SOF sampling factors that
/// libjpeg-turbo's `tj3Compress8` uses for CMYK: components 0 and 3
/// (C and K) get the luma sampling factors, components 1 and 2 (M and Y)
/// stay at (1, 1). Per-MCU layout therefore emits `h_samp * v_samp` C
/// blocks, 1 M block (downsampled), 1 Y block (downsampled), then
/// `h_samp * v_samp` K blocks. No color conversion — CMYK samples are
/// encoded directly. Matches the SOF subsamp inference path so
/// `tj3DecompressHeader` reports the requested `TJSAMP_*` value back.
pub(super) fn compress_cmyk(params: &CompressParams<'_>) -> Result<Vec<u8>> {
    let (h_samp_u8, v_samp_u8) = params.subsampling.sampling_factors();
    let (h_samp, v_samp) = (h_samp_u8 as usize, v_samp_u8 as usize);

    // JPEG spec § B.2.3 caps an MCU at 10 blocks. CMYK applies the luma
    // sampling factors to comp 0 AND comp 3, so per-MCU block count is
    // `2 * h_samp * v_samp + 2`. S410 / S24 (h*v = 8) blow that to 18 and
    // produce streams that conforming decoders reject. tjunittest skips
    // these combinations (line 727) so it never tripped, but our public
    // `compress()` API would silently emit invalid JPEGs.
    let blocks_per_mcu: usize = 2 * h_samp * v_samp + 2;
    if blocks_per_mcu > 10 {
        return Err(JpegError::Unsupported(format!(
            "CMYK with subsampling {:?} would emit {} blocks per MCU; JPEG spec § B.2.3 caps at 10. \
             Use a less aggressive subsampling for CMYK input.",
            params.subsampling, blocks_per_mcu
        )));
    }

    compress_direct_planar(params, &DirectPlanarSpec::cmyk(h_samp, v_samp))
}

/// Encode a colorspace that is stored plane-by-plane with no colour
/// conversion: CMYK (`JCS_CMYK`) or RGB-direct (`JCS_RGB`).
///
/// Every option in `params` applies. That is the whole point of this function
/// existing: both colorspaces used to sit behind an early return into a
/// narrower signature, and each dropped the options it could not express —
/// five of them for CMYK (#313), six for RGB-direct (#343), all silently.
fn compress_direct_planar(params: &CompressParams<'_>, spec: &DirectPlanarSpec) -> Result<Vec<u8>> {
    let CompressParams {
        pixels,
        width,
        height,
        quality,
        dct_method,
        restart_interval,
        custom_quant,
        custom_dc_huffman,
        custom_ac_huffman,
        optimize_huffman,
        smoothing_factor,
        ..
    } = *params;
    let components: usize = spec.components();
    let (max_h, max_v) = spec.max_sampling();

    let quant_table: [u16; 64] = match custom_quant.and_then(|tables| tables[0]) {
        Some(table) => table,
        None => tables::quality_scale_quant_table(&tables::STD_LUMINANCE_QUANT_TABLE, quality),
    };
    let dct: BlockDct = BlockDct::new(&crate::simd::detect_encoder(), dct_method, &quant_table);

    let ResolvedHuffman {
        dc_luma: default_dc_table,
        ac_luma: default_ac_table,
        dc_luma_bits,
        dc_luma_values,
        ac_luma_bits,
        ac_luma_values,
        ..
    } = ResolvedHuffman::resolve(custom_dc_huffman, custom_ac_huffman);

    // De-interleave into one plane per component at full resolution. Sub-
    // sampling happens per block during the scan so the SIMD downsample
    // helpers run, except under smoothing where the filter needs the whole
    // neighbourhood up front.
    let num_pixels: usize = width * height;
    let mut planes: Vec<Vec<u8>> = vec![vec![0u8; num_pixels]; components];
    for pixel in 0..num_pixels {
        for (component, plane) in planes.iter_mut().enumerate() {
            plane[pixel] = pixels[pixel * components + component];
        }
    }

    let mcu_w: usize = max_h * 8;
    let mcu_h: usize = max_v * 8;
    let mcus_x: usize = width.div_ceil(mcu_w);
    let mcus_y: usize = height.div_ceil(mcu_h);
    let padded_w: usize = mcus_x * mcu_w;
    let padded_h: usize = mcus_y * mcu_h;

    // Pad to the MCU grid the way C does (#340), rather than letting the
    // per-block edge path clamp.
    //
    // C pads twice by different rules: the input side completes a row group
    // (`jcprepct.c:171-178`), the output side fills the iMCU by repeating the
    // last *downsampled* row (`:197-205`). Carried back to full resolution the
    // second rule differs per component — one sampled at the maximum
    // downsamples 1:1, so repeating its last output row is repeating its last
    // input row, while one subsampled `v` ways means repeating the last
    // complete group of `v` input rows. A single rule cannot serve both, and a
    // plain clamp serves neither once `v > 1`.
    //
    // Smoothing changes this again: it needs context rows, which moves the
    // whole prep controller onto `pre_process_context` (`jcprepct.c:220-299`),
    // and that routine has no output-side padding at all — every component
    // falls back to a plain last-row repeat, including the ones C declines to
    // smooth. `need_context_rows` is pipeline-wide, not per component.
    let smoothing_on: bool = smoothing_factor > 0;
    let pad_to_mcu_grid = |plane: &[u8], row_group_height: usize| {
        pad_plane_to_mcu_grid(plane, width, height, padded_w, padded_h, row_group_height)
    };
    let smooth_full_size = |plane: &[u8]| {
        fullsize_smooth_plane(
            &pad_to_mcu_grid(plane, 1),
            padded_w,
            padded_h,
            smoothing_factor,
        )
    };

    // Which components get smoothed follows `jcsample.c:506-553`, not the
    // colorspace: a component at the maximum takes `fullsize_smooth_downsample`,
    // one halved in both axes takes `h2v2_smooth_downsample`, and any other
    // ratio clears `smoothok` and falls back to the plain downsample with a
    // JTRC_SMOOTH_NOTIMPL trace — which is what the unsmoothed path does.
    let mut smoothed_halved: Vec<Option<Vec<u8>>> = vec![None; components];
    let mut prepared: Vec<Vec<u8>> = Vec::with_capacity(components);
    for (component, plane) in planes.iter().enumerate() {
        let (h_factor, v_factor) = spec.downsample_factor(component);
        let at_maximum: bool = h_factor == 1 && v_factor == 1;
        if smoothing_on && h_factor == 2 && v_factor == 2 {
            smoothed_halved[component] = Some(h2v2_smooth_downsample_plane(
                &pad_to_mcu_grid(plane, 1),
                padded_w,
                padded_h,
                smoothing_factor,
            ));
        }
        prepared.push(match (smoothing_on, at_maximum) {
            (true, true) => smooth_full_size(plane),
            (true, false) => pad_to_mcu_grid(plane, 1),
            (false, _) => pad_to_mcu_grid(plane, v_factor),
        });
    }
    let planes: Vec<Vec<u8>> = prepared;

    // A component's blocks tile the MCU at its own resolution. Its size decides
    // which of them are dummies (`jccoefct.c`): one past the edge of the
    // picture is, but one that merely straddles it is real and reads the
    // padding above.
    let scan_components = (0..components)
        .map(|component| {
            let (h, v) = spec.sampling[component];
            ScanComponent {
                dct: &dct,
                // Pre-smoothed planes have the component's own resolution.
                step: match smoothed_halved[component] {
                    Some(_) => (1, 1),
                    None => spec.downsample_factor(component),
                },
                factors: (h, v),
                size: (
                    (width * h).div_ceil(max_h * 8),
                    (height * v).div_ceil(max_v * 8),
                ),
            }
        })
        .collect();
    let mut scan: McuScan = McuScan::new(scan_components, mcus_x);
    let scan_planes: Vec<Plane> = planes
        .iter()
        .zip(&smoothed_halved)
        .map(|(plane, halved)| match halved {
            Some(halved) => Plane::whole(halved, padded_w / 2, padded_h / 2),
            None => Plane::whole(plane, padded_w, padded_h),
        })
        .collect();

    // Optimized Huffman runs the scan twice, as C's `optimize_coding` does
    // (`jcmaster.c`): once to count symbols, once to emit them. Re-deriving
    // the coefficients costs a second FDCT pass but keeps memory flat, which
    // matters more here — a four-component image buffers a third more blocks
    // than a three-component one.
    let optimized_tables: Option<(HuffmanTableSpec, HuffmanTableSpec)> = if optimize_huffman {
        let mut counter: SymbolCounter = SymbolCounter::new(vec![0; components], restart_interval);
        scan.transform_picture(&scan_planes, mcus_y, |scan, blocks, mcus| {
            counter.add(scan, blocks, mcus)
        });
        let [dc_counts, ac_counts] = &counter.counts[0];
        Some((
            crate::encode::huff_opt::gen_optimal_table(dc_counts),
            crate::encode::huff_opt::gen_optimal_table(ac_counts),
        ))
    } else {
        None
    };

    // Every component shares table slot 0 (`jcparam.c:365-390`), so there is
    // one DC and one AC table regardless of which mode produced them.
    let (dc_bits, dc_values, ac_bits, ac_values): (&[u8; 17], &[u8], &[u8; 17], &[u8]) =
        match &optimized_tables {
            Some(((dc_bits, dc_values), (ac_bits, ac_values))) => {
                (dc_bits, dc_values, ac_bits, ac_values)
            }
            None => (
                &dc_luma_bits,
                &dc_luma_values,
                &ac_luma_bits,
                &ac_luma_values,
            ),
        };
    let dc_table: HuffTable = match &optimized_tables {
        Some(_) => build_huff_table(dc_bits, dc_values),
        None => default_dc_table,
    };
    let ac_table: HuffTable = match &optimized_tables {
        Some(_) => build_huff_table(ac_bits, ac_values),
        None => default_ac_table,
    };

    let mut bit_writer = BitWriter::for_frame(width, height);
    let mut coder: ScanCoder =
        ScanCoder::new(vec![[&dc_table, &ac_table]; components], restart_interval);
    scan.transform_picture(&scan_planes, mcus_y, |scan, blocks, mcus| {
        coder.code(&mut bit_writer, scan, blocks, mcus)
    });

    bit_writer.flush();

    let mut output = Vec::with_capacity(bit_writer.data().len() + 1024);

    marker_writer::write_soi(&mut output);
    // No JFIF APP0 (#339). `jpeg_set_colorspace` clears `write_JFIF_header` and
    // re-enables it only for JCS_GRAYSCALE and JCS_YCbCr (`jcparam.c:357-392`);
    // JCS_CMYK and JCS_RGB set `write_Adobe_marker` alone. JFIF is defined for
    // grayscale and YCbCr only, so an APP0 here asserts something untrue about
    // the data — and cost 18 bytes in every CMYK file we wrote.
    marker_writer::write_app14_adobe(&mut output, 0);

    // ICC profile immediately after APP14, matching C cjpeg's marker order.
    if let Some(icc) = &spec.icc_profile {
        marker_writer::write_app2_icc(&mut output, icc);
    }

    marker_writer::write_dqt(&mut output, 0, &quant_table);

    // Component IDs are the ASCII initials libjpeg writes (#339):
    // 'C','M','Y','K' or 'R','G','B' (`jcparam.c:365-390`).
    let sof_components: Vec<(u8, u8, u8, u8)> = spec
        .component_ids
        .iter()
        .zip(spec.sampling.iter())
        .map(|(&id, &(h, v))| (id, h as u8, v as u8, 0))
        .collect();
    let write_frame_header = marker_writer::sequential_frame_header(&[&quant_table]);
    write_frame_header(&mut output, width as u16, height as u16, &sof_components);

    marker_writer::write_dht(&mut output, 0, 0, dc_bits, dc_values);
    marker_writer::write_dht(&mut output, 1, 0, ac_bits, ac_values);

    if restart_interval > 0 {
        marker_writer::write_dri(&mut output, restart_interval);
    }

    // SOS references the same IDs the SOF declared.
    let scan_components: Vec<(u8, u8, u8)> = spec
        .component_ids
        .iter()
        .map(|&id| (id, 0u8, 0u8))
        .collect();
    marker_writer::write_sos(&mut output, &scan_components);

    output.extend_from_slice(bit_writer.data());

    marker_writer::write_eoi(&mut output);

    Ok(output)
}

/// Compress RGB pixels directly without color conversion (JCS_RGB / `cjpeg -rgb`).
///
/// Component IDs follow C libjpeg-turbo convention: R=82('R'), G=71('G'), B=66('B').
/// The R component carries the requested sampling factor; G and B use 1x1,
/// matching cjpeg `-rgb -sample HxV`.
/// Produces Adobe APP14 marker with transform=0 (no JFIF APP0).
///
/// This signature carries only quality and the DCT method. Anything else the
/// caller set — restart interval, custom tables, optimized Huffman, smoothing —
/// has to reach [`compress_rgb_direct_with_params`], which is what `Encoder`
/// uses. Routing through here instead is what made all six silently vanish
/// (#343).
pub fn compress_rgb_direct(
    pixels: &[u8],
    width: usize,
    height: usize,
    quality: u8,
    dct_method: DctMethod,
    icc_profile: Option<&[u8]>,
) -> Result<Vec<u8>> {
    compress_rgb_direct_with_params(
        &CompressParams::new(
            pixels,
            width,
            height,
            PixelFormat::Rgb,
            quality,
            Subsampling::S444,
        )
        .dct_method(dct_method),
        icc_profile,
    )
}

/// Compress RGB pixels as `JCS_RGB`, honouring every option in `params`.
///
/// `jpeg_set_colorspace(JCS_RGB)` defaults all three components to 1x1
/// (`jcparam.c:367-373`), but cjpeg applies an explicit `-sample` after those
/// defaults (`cjpeg.c:544-552,609-611`). Accordingly, `params.subsampling`
/// controls R's sampling factor while G and B remain 1x1. This is RGB component
/// sampling, not JFIF/YCbCr chroma subsampling.
pub fn compress_rgb_direct_with_params(
    params: &CompressParams<'_>,
    icc_profile: Option<&[u8]>,
) -> Result<Vec<u8>> {
    if params.width == 0 || params.height == 0 {
        return Err(JpegError::CorruptData(
            "image dimensions must be non-zero".to_string(),
        ));
    }
    if params.width > 65535 || params.height > 65535 {
        return Err(JpegError::CorruptData(format!(
            "JPEG dimensions must be <= 65535, got {}x{}",
            params.width, params.height
        )));
    }
    let expected_size: usize =
        ImageLayout::packed(params.width, params.height, 3, "direct-RGB encode input")?
            .total_bytes();
    if params.pixels.len() < expected_size {
        return Err(JpegError::BufferTooSmall {
            need: expected_size,
            got: params.pixels.len(),
        });
    }

    compress_direct_planar(
        params,
        &DirectPlanarSpec::rgb_direct(params.subsampling, icc_profile),
    )
}

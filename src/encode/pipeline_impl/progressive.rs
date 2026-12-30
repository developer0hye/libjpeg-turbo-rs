use super::block_dct::{BlockDct, Plane};
use super::mcu::{frame_components, transform_planes};
use super::{
    build_huff_table, convert_to_ycbcr, encode_progressive_dc_scan, format, inject_metadata,
    marker_writer, resolve_quant_tables, tables, vec, BitWriter, CompressParams, DctMethod,
    HuffTable, ImageLayout, JpegError, PixelFormat, ProgressiveScan, Result, ScanScript,
    Subsampling, ToString, Vec,
};
use crate::encode::ac_scan::{AcBlocks, AcScan};

/// Per-component block layout for progressive encoding.
#[derive(Clone, Copy)]
pub(super) struct CompLayout {
    pub(super) blocks_x: usize,
    pub(super) h_blocks: usize,
    pub(super) v_blocks: usize,
}

/// Compress as progressive JPEG (SOF2, multi-scan).
///
/// Buffers all DCT coefficients, then encodes across multiple scans
/// following the default `simple_progression()` scan script.
pub fn compress_progressive(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    quality: u8,
    subsampling: Subsampling,
    dct_method: DctMethod,
) -> Result<Vec<u8>> {
    compress_progressive_with_restart(
        pixels,
        width,
        height,
        pixel_format,
        quality,
        subsampling,
        dct_method,
        0,
        0,
        None,
    )
}

/// Compress as progressive JPEG (SOF2) with an explicit restart interval.
///
/// `restart_interval` is the number of MCUs between restart markers
/// (0 disables restart marker insertion). `restart_in_rows` is the
/// per-row restart hint that, when non-zero, takes precedence: every
/// scan recomputes its restart_interval as `restart_in_rows * MCUs_per_row`
/// based on whether that scan is interleaved or non-interleaved. This
/// mirrors `jcmaster.c`, where DC interleaved scans use the iMCU width and
/// non-interleaved AC scans use the per-component `width_in_blocks` to
/// derive the per-scan restart distance — required for byte-parity with
/// `cjpeg -r N -p`.
#[allow(clippy::too_many_arguments)]
pub fn compress_progressive_with_restart(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    quality: u8,
    subsampling: Subsampling,
    dct_method: DctMethod,
    restart_interval: u16,
    restart_in_rows: u16,
    custom_quant: Option<&[Option<[u16; 64]>; 4]>,
) -> Result<Vec<u8>> {
    use crate::encode::progressive::simple_progression;

    let is_grayscale = pixel_format == PixelFormat::Grayscale;
    let num_components = if is_grayscale { 1 } else { 3 };
    let scans = simple_progression(num_components);

    compress_progressive_with_scans(
        pixels,
        width,
        height,
        pixel_format,
        quality,
        subsampling,
        &scans,
        dct_method,
        restart_interval,
        restart_in_rows,
        custom_quant,
        false,
    )
}

/// Compress as progressive JPEG (SOF2) with a user-supplied scan script.
///
/// Same as `compress_progressive` but uses the provided `ScanScript` entries
/// instead of the default `simple_progression()` scan order.
#[allow(clippy::too_many_arguments)]
pub fn compress_progressive_custom(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    quality: u8,
    subsampling: Subsampling,
    script: &[ScanScript],
    dct_method: DctMethod,
) -> Result<Vec<u8>> {
    compress_progressive_custom_with_restart(
        pixels,
        width,
        height,
        pixel_format,
        quality,
        subsampling,
        script,
        dct_method,
        0,
        0,
        None,
    )
}

/// Same as `compress_progressive_custom` but with an explicit restart interval.
#[allow(clippy::too_many_arguments)]
pub fn compress_progressive_custom_with_restart(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    quality: u8,
    subsampling: Subsampling,
    script: &[ScanScript],
    dct_method: DctMethod,
    restart_interval: u16,
    restart_in_rows: u16,
    custom_quant: Option<&[Option<[u16; 64]>; 4]>,
) -> Result<Vec<u8>> {
    // Before anything else: the scan coders take `ss..=se` to lie within a block
    // (issue #610).
    let scans: Vec<ProgressiveScan> =
        crate::encode::progressive::scans_from_script(script, pixel_format)?;

    compress_progressive_with_scans(
        pixels,
        width,
        height,
        pixel_format,
        quality,
        subsampling,
        &scans,
        dct_method,
        restart_interval,
        restart_in_rows,
        custom_quant,
        false,
    )
}

/// Compress RGB pixels as a progressive `JCS_RGB` stream (`cjpeg -rgb -progressive`).
///
/// Progressive coding is colorspace-agnostic in C — `jcmaster.c` builds the
/// scan script from the component count, not the colorspace — so this is the
/// ordinary progressive encoder with the colour conversion skipped, every
/// component on table slot 0, and the RGB markers (#345).
pub fn compress_progressive_rgb_direct(
    params: &CompressParams<'_>,
    icc_profile: Option<&[u8]>,
    restart_in_rows: u16,
) -> Result<Vec<u8>> {
    compress_progressive_rgb_direct_scripted(params, icc_profile, restart_in_rows, None)
}

/// [`compress_progressive_rgb_direct`] with the caller's scan script, when
/// there is one (`cjpeg -rgb -scans`, P4-210).
pub(crate) fn compress_progressive_rgb_direct_scripted(
    params: &CompressParams<'_>,
    icc_profile: Option<&[u8]>,
    restart_in_rows: u16,
    script: Option<&[ScanScript]>,
) -> Result<Vec<u8>> {
    use crate::encode::progressive::{scans_from_script, simple_progression_for};

    let scans: Vec<ProgressiveScan> = match script {
        // Validated before anything else, as on the YCbCr path (issue #610).
        Some(script) => scans_from_script(script, PixelFormat::Rgb)?,
        // JCS_RGB is not YCbCr, so it takes C's 14-scan all-purpose script
        // rather than the 10-scan one tuned for chroma (`jcparam.c`).
        None => simple_progression_for(3, false),
    };
    let base: Vec<u8> = compress_progressive_with_scans(
        params.pixels,
        params.width,
        params.height,
        PixelFormat::Rgb,
        params.quality,
        params.subsampling,
        &scans,
        params.dct_method,
        params.restart_interval,
        restart_in_rows,
        params.custom_quant,
        true,
    )?;
    match icc_profile {
        Some(icc) => inject_metadata(&base, Some(icc), None),
        None => Ok(base),
    }
}

/// Shared progressive encoding logic used by both default and custom scan scripts.
#[allow(clippy::too_many_arguments)]
fn compress_progressive_with_scans(
    pixels: &[u8],
    width: usize,
    height: usize,
    pixel_format: PixelFormat,
    quality: u8,
    subsampling: Subsampling,
    scans: &[ProgressiveScan],
    dct_method: DctMethod,
    restart_interval: u16,
    restart_in_rows: u16,
    custom_quant: Option<&[Option<[u16; 64]>; 4]>,
    direct_rgb: bool,
) -> Result<Vec<u8>> {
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
        ImageLayout::packed(width, height, bpp, "progressive encode input")?.total_bytes();
    if pixels.len() < expected_size {
        return Err(JpegError::BufferTooSmall {
            need: expected_size,
            got: pixels.len(),
        });
    }

    let is_grayscale = pixel_format == PixelFormat::Grayscale;

    let enc_simd = crate::simd::detect_encoder();
    let (luma_quant, chroma_quant) = resolve_quant_tables(custom_quant, quality);
    // All three JCS_RGB components use quantization slot 0, so the second
    // table is the first one; the DQT for slot 1 is suppressed below.
    let chroma_quant: [u16; 64] = if direct_rgb { luma_quant } else { chroma_quant };
    let luma_dct: BlockDct = BlockDct::new(&enc_simd, dct_method, &luma_quant);
    let chroma_dct: BlockDct = BlockDct::new(&enc_simd, dct_method, &chroma_quant);

    // `JCS_RGB` skips colour conversion entirely and encodes the three
    // channels as components (`jcparam.c:365-370`). Everything downstream is
    // colorspace-agnostic — progressive coding operates on coefficients — so
    // the only differences are which planes go in, that all three components
    // share table slot 0, and the markers.
    let (y_plane, cb_plane, cr_plane) = if direct_rgb {
        let num_pixels: usize = width * height;
        let mut red: Vec<u8> = vec![0u8; num_pixels];
        let mut green: Vec<u8> = vec![0u8; num_pixels];
        let mut blue: Vec<u8> = vec![0u8; num_pixels];
        for pixel in 0..num_pixels {
            red[pixel] = pixels[pixel * 3];
            green[pixel] = pixels[pixel * 3 + 1];
            blue[pixel] = pixels[pixel * 3 + 2];
        }
        (red, green, blue)
    } else {
        convert_to_ycbcr(
            pixels,
            width,
            height,
            pixel_format,
            enc_simd.rgb_to_ycbcr_row,
        )?
    };

    let (h_samp, v_samp) = if is_grayscale {
        (1usize, 1usize)
    } else {
        let (h, v) = subsampling.sampling_factors();
        (h as usize, v as usize)
    };
    let mcus_x = width.div_ceil(8 * h_samp);
    let mcus_y = height.div_ceil(8 * v_samp);

    let comp_layouts: Vec<CompLayout> = if is_grayscale {
        vec![CompLayout {
            blocks_x: mcus_x,
            h_blocks: 1,
            v_blocks: 1,
        }]
    } else {
        vec![
            CompLayout {
                blocks_x: mcus_x * h_samp,
                h_blocks: h_samp,
                v_blocks: v_samp,
            },
            CompLayout {
                blocks_x: mcus_x,
                h_blocks: 1,
                v_blocks: 1,
            },
            CompLayout {
                blocks_x: mcus_x,
                h_blocks: 1,
                v_blocks: 1,
            },
        ]
    };

    // Per-component actual block counts (width_in_blocks × height_in_blocks).
    // For non-interleaved AC scans, C libjpeg-turbo only encodes this many blocks,
    // not the MCU-padded count. Must match decoder expectations from SOF2 dimensions.
    let comp_wib: Vec<usize> = if is_grayscale {
        vec![width.div_ceil(8)]
    } else {
        vec![
            width.div_ceil(8),          // Y
            width.div_ceil(h_samp * 8), // Cb
            width.div_ceil(h_samp * 8), // Cr
        ]
    };
    let comp_hib: Vec<usize> = if is_grayscale {
        vec![height.div_ceil(8)]
    } else {
        vec![
            height.div_ceil(8),          // Y
            height.div_ceil(v_samp * 8), // Cb
            height.div_ceil(v_samp * 8), // Cr
        ]
    };

    // All quantized coefficients of each component.
    let coeff_bufs: Vec<Vec<[i16; 64]>> = transform_planes(
        &frame_components(
            &luma_dct,
            (!is_grayscale).then_some(&chroma_dct),
            (h_samp, v_samp),
            (width, height),
        ),
        &[&y_plane, &cb_plane, &cr_plane].map(|samples| Plane::whole(samples, width, height)),
        mcus_x,
        mcus_y,
    );

    // Assemble output
    let mut output = Vec::with_capacity(width * height * 2);

    marker_writer::write_soi(&mut output);
    // JFIF is defined for grayscale and YCbCr only. `jpeg_set_colorspace` sets
    // `write_Adobe_marker` for JCS_RGB and leaves `write_JFIF_header` clear
    // (`jcparam.c:357-370`), same as it does for CMYK (#339).
    if direct_rgb {
        marker_writer::write_app14_adobe(&mut output, 0);
    } else {
        marker_writer::write_app0_jfif(&mut output);
    }

    // Quantization tables
    marker_writer::write_dqt(&mut output, 0, &luma_quant);
    if !is_grayscale && !direct_rgb {
        marker_writer::write_dqt(&mut output, 1, &chroma_quant);
    }

    // SOF2 (progressive)
    if is_grayscale {
        let components = vec![(1, 1, 1, 0)];
        marker_writer::write_sof2(&mut output, width as u16, height as u16, &components);
    } else if direct_rgb {
        // ASCII initials and quantization slot 0 for all three. An explicit
        // sampling request raises the first component just like cjpeg
        // `-rgb -sample HxV,1x1,1x1`.
        let components = vec![
            (b'R', h_samp as u8, v_samp as u8, 0),
            (b'G', 1, 1, 0),
            (b'B', 1, 1, 0),
        ];
        marker_writer::write_sof2(&mut output, width as u16, height as u16, &components);
    } else {
        let components = vec![
            (1, h_samp as u8, v_samp as u8, 0),
            (2, 1, 1, 1),
            (3, 1, 1, 1),
        ];
        marker_writer::write_sof2(&mut output, width as u16, height as u16, &components);
    }

    // Single BitWriter reused across all scans (reset instead of reallocate).
    let mut bit_writer: BitWriter = BitWriter::for_progressive_scan(width, height);

    let mut ac_scan: AcScan = AcScan::new();

    // Encode each scan with per-scan optimized Huffman tables.
    // DC first scans (ss=0, se=0, ah=0): gather DC frequencies, generate optimal
    // table, write DHT, encode. DC refine scans (ah>0): no DHT, just encode.
    // AC scans (ss>0): gather AC frequencies, generate optimal table, write DHT, encode.
    //
    // Track the last-emitted DRI value across scans. C `jcmarker.c::write_scan_header`
    // only emits DRI when `restart_interval` differs from the previous scan's value
    // (initial 0); we mirror that to avoid duplicate DRI markers.
    let mut last_ri: u16 = 0;
    for scan in scans {
        // Per-scan restart_interval: when `restart_in_rows` is set, derive
        // it from the scan's MCUs_per_row. Interleaved DC scans use the iMCU
        // width (mcus_x); non-interleaved AC scans (single component) use
        // that component's width_in_blocks. Otherwise inherit the
        // user-provided MCU count unchanged.
        let restart_interval: u16 = if restart_in_rows > 0 {
            let mcus_per_row: usize = if scan.component_indices.len() > 1 {
                mcus_x
            } else {
                comp_wib[scan.component_indices[0]]
            };
            (restart_in_rows as usize)
                .saturating_mul(mcus_per_row)
                .min(65535) as u16
        } else {
            restart_interval
        };
        let is_dc_scan: bool = scan.ss == 0 && scan.se == 0;
        let is_first_scan: bool = scan.ah == 0;

        // Stack-allocate SOS component list (max 3 components in JPEG).
        let mut sos_comps: [(u8, u8, u8); 3] = [(0, 0, 0); 3];
        let sos_len: usize = scan.component_indices.len();
        for (idx, &ci) in scan.component_indices.iter().enumerate() {
            let comp_id: u8 = if direct_rgb {
                b"RGB"[ci]
            } else {
                (ci + 1) as u8
            };
            // JCS_RGB puts every component on table slot 0; YCbCr splits luma
            // and chroma across slots 0 and 1.
            let tbl_idx: u8 = if direct_rgb || ci == 0 { 0 } else { 1 };
            let dc_tbl: u8 = if is_dc_scan { tbl_idx } else { 0 };
            let ac_tbl: u8 = if is_dc_scan { 0 } else { tbl_idx };
            sos_comps[idx] = (comp_id, dc_tbl, ac_tbl);
        }
        let sos_slice: &[(u8, u8, u8)] = &sos_comps[..sos_len];

        // A single-component scan is non-interleaved (T.81 A.2.2): C walks
        // that component's own width_in_blocks x height_in_blocks grid in
        // raster order, one block per MCU, not the frame's MCU grid. The AC
        // path below already does; DC scans take the same geometry from here
        // (found by byte comparison with `cjpeg -scans` while fixing #610).
        let (scan_layouts, scan_mcus_x, scan_mcus_y): (Vec<CompLayout>, usize, usize) =
            if scan.component_indices.len() == 1 {
                let ci: usize = scan.component_indices[0];
                let mut layouts: Vec<CompLayout> = comp_layouts.clone();
                layouts[ci].h_blocks = 1;
                layouts[ci].v_blocks = 1;
                (layouts, comp_wib[ci], comp_hib[ci])
            } else {
                (comp_layouts.clone(), mcus_x, mcus_y)
            };

        if is_dc_scan && is_first_scan {
            // DC first scan: gather DC symbol frequencies, generate optimal tables,
            // write DHT markers before SOS.
            let mut dc_luma_freq = [0u32; 257];
            let mut dc_chroma_freq = [0u32; 257];
            // Seed pseudo-symbol to ensure valid table even if no symbols appear
            dc_luma_freq[256] = 1;
            dc_chroma_freq[256] = 1;

            let mut prev_dc: [i16; 4] = [0i16; 4];
            let ri_dc_gather: u32 = restart_interval as u32;
            let mut mcu_idx_gather: u32 = 0;
            for mcu_y in 0..scan_mcus_y {
                for mcu_x in 0..scan_mcus_x {
                    if ri_dc_gather > 0
                        && mcu_idx_gather > 0
                        && mcu_idx_gather.is_multiple_of(ri_dc_gather)
                    {
                        // DC predictor reset at the restart boundary —
                        // mirror the encode loop so the diff symbol
                        // category histogram matches what's actually
                        // emitted under restart.
                        prev_dc = [0i16; 4];
                    }
                    for (scan_ci, &ci) in scan.component_indices.iter().enumerate() {
                        let layout = &scan_layouts[ci];
                        // JCS_RGB puts all three components on table slot 0,
                        // so their DC statistics belong to the same histogram —
                        // splitting them would fit the table to a distribution
                        // no scan actually has.
                        let freq = if direct_rgb || ci == 0 {
                            &mut dc_luma_freq
                        } else {
                            &mut dc_chroma_freq
                        };
                        for bv in 0..layout.v_blocks {
                            for bh in 0..layout.h_blocks {
                                let bx: usize = mcu_x * layout.h_blocks + bh;
                                let by: usize = mcu_y * layout.v_blocks + bv;
                                let block: &[i16; 64] = &coeff_bufs[ci][by * layout.blocks_x + bx];
                                let dc: i16 = block[0] >> scan.al;
                                let diff: i16 = dc.wrapping_sub(prev_dc[scan_ci]);
                                prev_dc[scan_ci] = dc;
                                crate::encode::huff_opt::gather_dc_symbol(diff, freq);
                            }
                        }
                    }
                    mcu_idx_gather = mcu_idx_gather.wrapping_add(1);
                }
            }

            // Emit only the table slots this scan's components use, as C's
            // `jcphuff.c` does (`did[tbl]`): a scan of Cb and Cr alone carries no
            // luminance table, a scan of Y alone no chrominance one.
            let uses_luma_slot: bool = scan
                .component_indices
                .iter()
                .any(|&ci| direct_rgb || ci == 0);
            let (dc_luma_bits, dc_luma_values) =
                crate::encode::huff_opt::gen_optimal_table(&dc_luma_freq);
            if uses_luma_slot {
                marker_writer::write_dht(&mut output, 0, 0, &dc_luma_bits, &dc_luma_values);
            }

            if !is_grayscale && !direct_rgb {
                let (dc_chroma_bits, dc_chroma_values) =
                    crate::encode::huff_opt::gen_optimal_table(&dc_chroma_freq);
                if scan.component_indices.iter().any(|&ci| ci > 0) {
                    marker_writer::write_dht(&mut output, 0, 1, &dc_chroma_bits, &dc_chroma_values);
                }

                if restart_interval != last_ri {
                    if restart_interval > 0 {
                        marker_writer::write_dri(&mut output, restart_interval);
                    }
                    last_ri = restart_interval;
                }
                marker_writer::write_sos_progressive(
                    &mut output,
                    sos_slice,
                    scan.ss,
                    scan.se,
                    scan.ah,
                    scan.al,
                );

                let dc_luma_table: HuffTable = build_huff_table(&dc_luma_bits, &dc_luma_values);
                let dc_chroma_table: HuffTable =
                    build_huff_table(&dc_chroma_bits, &dc_chroma_values);
                encode_progressive_dc_scan(
                    &coeff_bufs,
                    &scan_layouts,
                    scan,
                    scan_mcus_x,
                    scan_mcus_y,
                    &dc_luma_table,
                    &dc_chroma_table,
                    &mut output,
                    restart_interval,
                );
            } else {
                if restart_interval != last_ri {
                    if restart_interval > 0 {
                        marker_writer::write_dri(&mut output, restart_interval);
                    }
                    last_ri = restart_interval;
                }
                marker_writer::write_sos_progressive(
                    &mut output,
                    sos_slice,
                    scan.ss,
                    scan.se,
                    scan.ah,
                    scan.al,
                );

                let dc_luma_table: HuffTable = build_huff_table(&dc_luma_bits, &dc_luma_values);
                // Grayscale never reaches components 1 and 2; JCS_RGB reaches
                // them but codes them with slot 0, so both arms pass the same
                // table twice rather than a chrominance table that is not in
                // the stream.
                let dc_chroma_table: HuffTable = if direct_rgb {
                    build_huff_table(&dc_luma_bits, &dc_luma_values)
                } else {
                    build_huff_table(&tables::DC_CHROMINANCE_BITS, &tables::DC_CHROMINANCE_VALUES)
                };
                encode_progressive_dc_scan(
                    &coeff_bufs,
                    &scan_layouts,
                    scan,
                    scan_mcus_x,
                    scan_mcus_y,
                    &dc_luma_table,
                    &dc_chroma_table,
                    &mut output,
                    restart_interval,
                );
            }
        } else if is_dc_scan {
            // DC refinement scan (ah > 0): no DHT needed, just write SOS and encode.
            let dc_luma_table: HuffTable =
                build_huff_table(&tables::DC_LUMINANCE_BITS, &tables::DC_LUMINANCE_VALUES);
            let dc_chroma_table: HuffTable = if direct_rgb {
                build_huff_table(&tables::DC_LUMINANCE_BITS, &tables::DC_LUMINANCE_VALUES)
            } else {
                build_huff_table(&tables::DC_CHROMINANCE_BITS, &tables::DC_CHROMINANCE_VALUES)
            };
            if restart_interval != last_ri {
                if restart_interval > 0 {
                    marker_writer::write_dri(&mut output, restart_interval);
                }
                last_ri = restart_interval;
            }
            marker_writer::write_sos_progressive(
                &mut output,
                sos_slice,
                scan.ss,
                scan.se,
                scan.ah,
                scan.al,
            );
            encode_progressive_dc_scan(
                &coeff_bufs,
                &scan_layouts,
                scan,
                scan_mcus_x,
                scan_mcus_y,
                &dc_luma_table,
                &dc_chroma_table,
                &mut output,
                restart_interval,
            );
        } else {
            // AC scan, of one component.
            let ci: usize = scan.component_indices[0];
            let source: AcBlocks = AcBlocks {
                scan,
                restart_interval,
                blocks: &coeff_bufs[ci],
                stride: comp_layouts[ci].blocks_x,
                columns: comp_wib[ci],
                rows: comp_hib[ci],
            };
            ac_scan.read(&source)?;
            let (ac_bits, ac_values) = ac_scan.optimal_table();
            let table_id: u8 = if direct_rgb || ci == 0 { 0 } else { 1 };
            marker_writer::write_dht(&mut output, 1, table_id, &ac_bits, &ac_values);
            if restart_interval != last_ri {
                if restart_interval > 0 {
                    marker_writer::write_dri(&mut output, restart_interval);
                }
                last_ri = restart_interval;
            }
            marker_writer::write_sos_progressive(
                &mut output,
                sos_slice,
                scan.ss,
                scan.se,
                scan.ah,
                scan.al,
            );
            bit_writer.reset();
            let table: HuffTable = build_huff_table(&ac_bits, &ac_values);
            ac_scan.write(&source, &table, &mut bit_writer)?;
            bit_writer.flush();
            output.extend_from_slice(bit_writer.data());
        }
    }

    marker_writer::write_eoi(&mut output);

    Ok(output)
}

use super::{local_drain_bits, local_put_bits, CompLayout, HuffTable, Vec};

/// Encode a progressive DC scan directly into the output Vec.
///
/// Uses hoisted BitWriter state (local_put_bits) to avoid struct field
/// store-reload overhead per block. Writes directly into the output Vec,
/// eliminating the intermediate BitWriter allocation and final extend_from_slice.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_progressive_dc_scan(
    coeff_bufs: &[Vec<[i16; 64]>],
    comp_layouts: &[CompLayout],
    scan: &crate::encode::progressive::ProgressiveScan,
    mcus_x: usize,
    mcus_y: usize,
    dc_luma_table: &HuffTable,
    dc_chroma_table: &HuffTable,
    output: &mut Vec<u8>,
    restart_interval: u16,
) {
    let al: u8 = scan.al;
    let ah: u8 = scan.ah;
    let mut prev_dc: [i16; 4] = [0i16; 4];

    // Reserve capacity: worst-case ~32 bits per block per component, plus a
    // small per-MCU cushion that absorbs the worst-case 8-byte bit drain and
    // 2-byte RST marker every restart_interval MCUs.
    let total_blocks: usize = scan
        .component_indices
        .iter()
        .map(|&ci| {
            let layout = &comp_layouts[ci];
            mcus_x * mcus_y * layout.h_blocks * layout.v_blocks
        })
        .sum();
    let total_mcus: usize = mcus_x * mcus_y;
    let restart_overhead: usize = if restart_interval > 0 {
        total_mcus.div_ceil(restart_interval as usize) * 16
    } else {
        0
    };
    let reserve: usize = total_blocks * 4 + restart_overhead + 64;
    output.reserve(reserve);

    let ri: u32 = restart_interval as u32;

    unsafe {
        let base: usize = output.len();
        let mut pb: u64 = 0;
        let mut fb: i32 = 64;
        let mut buf: *mut u8 = output.as_mut_ptr().add(base);
        let mut mcu_count: u32 = 0;
        let mut rst_count: u8 = 0;

        for mcu_y in 0..mcus_y {
            for mcu_x in 0..mcus_x {
                if ri > 0 && mcu_count > 0 && mcu_count.is_multiple_of(ri) {
                    // Drain partial bits with 1-padding, write RST marker.
                    local_drain_bits(&mut pb, &mut fb, &mut buf);
                    // Reserve room for the 2-byte marker plus next-MCU worst case.
                    let written: usize = buf.offset_from(output.as_ptr().add(base)) as usize;
                    if written + 80 > reserve {
                        output.set_len(base + written);
                        output.reserve(reserve);
                        buf = output.as_mut_ptr().add(base + written);
                    }
                    *buf = 0xFF;
                    *buf.add(1) = 0xD0 + (rst_count & 7);
                    buf = buf.add(2);
                    pb = 0;
                    fb = 64;
                    prev_dc = [0i16; 4];
                    rst_count = (rst_count + 1) & 7;
                }

                for (scan_ci, &ci) in scan.component_indices.iter().enumerate() {
                    let layout = &comp_layouts[ci];
                    let dc_table: &HuffTable = if ci == 0 {
                        dc_luma_table
                    } else {
                        dc_chroma_table
                    };

                    for bv in 0..layout.v_blocks {
                        for bh in 0..layout.h_blocks {
                            let bx: usize = mcu_x * layout.h_blocks + bh;
                            let by: usize = mcu_y * layout.v_blocks + bv;
                            let block: &[i16; 64] = &coeff_bufs[ci][by * layout.blocks_x + bx];

                            // Ensure capacity: 16 bytes per block worst-case
                            let written: usize =
                                buf.offset_from(output.as_ptr().add(base)) as usize;
                            if written + 64 > reserve {
                                output.set_len(base + written);
                                output.reserve(reserve);
                                buf = output.as_mut_ptr().add(base + written);
                            }

                            if ah == 0 {
                                let dc: i16 = block[0] >> al;
                                let diff: i16 = dc.wrapping_sub(prev_dc[scan_ci]);
                                prev_dc[scan_ci] = dc;

                                if diff == 0 {
                                    local_put_bits(
                                        &mut pb,
                                        &mut fb,
                                        &mut buf,
                                        dc_table.ehufco[0] as u32,
                                        dc_table.ehufsi[0],
                                    );
                                } else {
                                    let abs_diff: u16 = diff.unsigned_abs();
                                    let category: u8 = 16 - abs_diff.leading_zeros() as u8;
                                    let magnitude: u16 =
                                        if diff > 0 { diff as u16 } else { !abs_diff };
                                    let huff_code: u32 = dc_table.ehufco[category as usize] as u32;
                                    let huff_size: u8 = dc_table.ehufsi[category as usize];
                                    let mag_masked: u32 =
                                        magnitude as u32 & ((1u32 << category) - 1);
                                    let combined: u32 = (huff_code << category) | mag_masked;
                                    local_put_bits(
                                        &mut pb,
                                        &mut fb,
                                        &mut buf,
                                        combined,
                                        huff_size + category,
                                    );
                                }
                            } else {
                                let bit: u32 = ((block[0] >> al) & 1) as u32;
                                local_put_bits(&mut pb, &mut fb, &mut buf, bit, 1);
                            }
                        }
                    }
                }
                mcu_count = mcu_count.wrapping_add(1);
            }
        }

        local_drain_bits(&mut pb, &mut fb, &mut buf);
        let final_len: usize = buf.offset_from(output.as_ptr().add(base)) as usize;
        output.set_len(base + final_len);
    }
}

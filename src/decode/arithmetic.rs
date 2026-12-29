// libjpeg-turbo-rs: alloc prelude (no_std support, issue #356)
/// Arithmetic entropy decoder for JPEG (ITU-T T.81).
///
/// Precise port of jdarith.c from libjpeg-turbo.
use crate::common::arith_tables::*;
use crate::common::error::{JpegError, Result};
use crate::common::quant_table::ZIGZAG_ORDER;
#[allow(unused_imports)]
use alloc::vec::Vec;
#[allow(unused_imports)]
use alloc::{format, vec};

#[derive(Clone, Copy)]
enum StatRef {
    Dc(usize, usize),
    Ac(usize, usize),
    Fixed(usize),
}

/// Arithmetic entropy decoder state.
///
/// Arithmetic conditioning/statistics arrays use NUM_ARITH_TBLS = 16 slots
/// per ITU-T T.81 / libjpeg-turbo jpeglib.h.
pub struct ArithDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    unread_marker: bool,

    c: i64,  // C register (use i64 to avoid overflow issues, matching JLONG)
    a: i64,  // A register
    ct: i32, // bit shift counter

    // jdarith.c signals spectral/magnitude overflow by setting `ct = -1`
    // (JWRN_ARITH_BAD_CODE) and every decode_mcu* variant starts with
    // `if (entropy->ct == -1) return TRUE;` — the rest of the restart
    // interval decodes to nothing. Without this, continuing to decode
    // with corrupted coder state can fabricate coefficients up to
    // ±0x8000 that a later Huffman re-encode cannot represent
    // (Fuzz Smoke run 30064906856, P4-35). Modeled as a separate flag
    // so `ct` keeps its pure bit-counter role.
    error_limbo: bool,

    pub last_dc_val: [i32; 4],
    dc_context: [usize; 4],

    dc_stats: [[u8; DC_STAT_BINS]; NUM_ARITH_TBLS],
    ac_stats: [[u8; AC_STAT_BINS]; NUM_ARITH_TBLS],
    fixed_bin: [u8; 4],

    arith_dc_l: [u8; NUM_ARITH_TBLS],
    arith_dc_u: [u8; NUM_ARITH_TBLS],
    #[allow(dead_code)]
    arith_ac_k: [u8; NUM_ARITH_TBLS],
}

/// Number of arithmetic coding tables per ITU-T T.81 (jpeglib.h `NUM_ARITH_TBLS`).
pub const NUM_ARITH_TBLS: usize = 16;

impl<'a> ArithDecoder<'a> {
    pub fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            unread_marker: false,
            c: 0,
            a: 0,
            ct: -16,
            error_limbo: false,
            last_dc_val: [0; 4],
            dc_context: [0; 4],
            dc_stats: [[0; DC_STAT_BINS]; NUM_ARITH_TBLS],
            ac_stats: [[0; AC_STAT_BINS]; NUM_ARITH_TBLS],
            fixed_bin: [113, 0, 0, 0],
            arith_dc_l: [0; NUM_ARITH_TBLS],
            arith_dc_u: [1; NUM_ARITH_TBLS],
            arith_ac_k: [5; NUM_ARITH_TBLS],
        }
    }

    pub fn set_dc_conditioning(&mut self, table: usize, l: u8, u: u8) {
        if table < NUM_ARITH_TBLS {
            self.arith_dc_l[table] = l;
            self.arith_dc_u[table] = u;
        }
    }

    pub fn set_ac_conditioning(&mut self, table: usize, kx: u8) {
        if table < NUM_ARITH_TBLS {
            self.arith_ac_k[table] = kx;
        }
    }

    /// Read next byte, matching jdarith.c get_byte + 0xFF handling.
    fn get_byte(&mut self) -> i32 {
        if self.unread_marker {
            return 0;
        }
        if self.pos >= self.data.len() {
            return 0;
        }
        let mut data = self.data[self.pos] as i32;
        self.pos += 1;

        if data == 0xFF {
            // Handle stuffed bytes and markers
            loop {
                if self.pos >= self.data.len() {
                    self.unread_marker = true;
                    return 0;
                }
                data = self.data[self.pos] as i32;
                self.pos += 1;
                if data != 0xFF {
                    break;
                }
                // Swallow extra 0xFF bytes
            }
            if data == 0 {
                data = 0xFF; // stuffed zero → restore 0xFF data
            } else {
                // Hit a marker — supply zeros until done
                self.unread_marker = true;
                data = 0;
            }
        }
        data
    }

    #[inline]
    fn renormalize(&mut self) {
        // Renormalization & data input per section D.2.6
        while self.a < 0x8000 {
            self.ct -= 1;
            if self.ct < 0 {
                // Need to fetch next data byte
                let data = self.get_byte();
                self.c = (self.c << 8) | data as i64;
                self.ct += 8;
                if self.ct < 0 {
                    // Need more initial bytes
                    self.ct += 1;
                    if self.ct == 0 {
                        // Got 2 initial bytes → re-init A
                        self.a = 0x8000;
                    }
                }
            }
            self.a <<= 1;
        }
    }

    /// T.81 D.2.4 and D.2.5 (jdarith.c arith_decode). Inlining this
    /// decision specializes the context selection at each call site.
    #[inline(always)]
    fn decode(&mut self, r: StatRef) -> Result<u8> {
        self.renormalize();

        // Fetch values from ARITAB
        let stat = match r {
            StatRef::Dc(tbl, idx) => &mut self.dc_stats[tbl][idx.min(DC_STAT_BINS - 1)],
            StatRef::Ac(tbl, idx) => &mut self.ac_stats[tbl][idx.min(AC_STAT_BINS - 1)],
            StatRef::Fixed(idx) => &mut self.fixed_bin[idx],
        };
        let sv = *stat as i32;
        let mut qe = ARITAB[(sv & 0x7F) as usize] as i64;
        let nl = (qe & 0xFF) as u8;
        qe >>= 8;
        let nm = (qe & 0xFF) as u8;
        qe >>= 8;
        // qe now contains Qe_Value

        // Decode per sections D.2.4 & D.2.5
        let mut temp = self.a - qe;
        self.a = temp;
        temp <<= self.ct;

        let mut sv_out = sv;
        if self.c >= temp {
            self.c -= temp;
            // Conditional LPS exchange
            if self.a < qe {
                self.a = qe;
                *stat = ((sv & 0x80) ^ nm as i32) as u8;
            } else {
                self.a = qe;
                *stat = ((sv & 0x80) ^ nl as i32) as u8;
                sv_out ^= 0x80; // Exchange LPS/MPS
            }
        } else if self.a < 0x8000 {
            // Conditional MPS exchange
            if self.a < qe {
                *stat = ((sv & 0x80) ^ nl as i32) as u8;
                sv_out ^= 0x80;
            } else {
                *stat = ((sv & 0x80) ^ nm as i32) as u8;
            }
        }

        Ok((sv_out >> 7) as u8)
    }

    /// Decode DC coefficient for one block (sequential arithmetic).
    ///
    /// Ported from jdarith.c decode_mcu (DC section).
    /// Context layout in dc_stats\[tbl\]:
    ///   [0..3]   = zero diff context (S0, SS, SP, SN)
    ///   [4..7]   = small positive diff context
    ///   [8..11]  = small negative diff context
    ///   [12..15] = large positive diff context
    ///   [16..19] = large negative diff context
    ///   [20..]   = magnitude category encoding (X1=20)
    pub fn decode_dc_sequential(
        &mut self,
        block: &mut [i16; 64],
        comp_idx: usize,
        dc_tbl: usize,
    ) -> Result<()> {
        let diff = self.decode_dc_difference::<false>(comp_idx, dc_tbl)?;
        if !self.error_limbo {
            self.last_dc_val[comp_idx] = (self.last_dc_val[comp_idx] + diff) & 0xFFFF;
            block[0] = self.last_dc_val[comp_idx] as i16;
        }
        Ok(())
    }

    pub(crate) fn decode_lossless_difference(
        &mut self,
        comp_idx: usize,
        dc_tbl: usize,
    ) -> Result<u16> {
        Ok(self.decode_dc_difference::<true>(comp_idx, dc_tbl)? as u16)
    }

    fn decode_dc_difference<const LOSSLESS: bool>(
        &mut self,
        comp_idx: usize,
        dc_tbl: usize,
    ) -> Result<i32> {
        if self.error_limbo {
            return Ok(0); // jdarith.c: `if (entropy->ct == -1) return TRUE;`
        }
        // S0 = dc_stats[tbl][dc_context[ci]]
        let s0 = self.dc_context[comp_idx];

        // Figure F.19: Decode_DC_DIFF — is difference zero?
        if self.decode(StatRef::Dc(dc_tbl, s0))? == 0 {
            self.dc_context[comp_idx] = 0;
            return Ok(0);
        }

        // Figure F.22: Decoding the sign of v
        let sign = self.decode(StatRef::Dc(dc_tbl, s0 + 1))? as usize;
        let st_base = s0 + 2 + sign; // SP (s0+2) for positive, SN (s0+3) for negative

        // Figure F.23: Decoding the magnitude category of v
        let mut m: i32 = self.decode(StatRef::Dc(dc_tbl, st_base))? as i32;
        // Track the stats bin position (st) for Figure F.24.
        // In C: st starts at st_base; if m!=0, st is set to dc_stats[tbl]+20
        // and advances through the magnitude loop.
        let mut st_pos: usize = st_base;
        if m != 0 {
            // Magnitude > 0, use X1 bins starting at index 20
            st_pos = 20;
            while self.decode(StatRef::Dc(dc_tbl, st_pos))? != 0 {
                m <<= 1;
                // v0.10.2 could write a DC jump of up to 65535 at a
                // signed wrap. Accept one extra magnitude bit for SOF11
                // only. It is consumed with the original QM context and
                // reduced to 16 bits at reconstruction (P4-341).
                let limit = if LOSSLESS { 0x1_0000 } else { 0x8000 };
                if m == limit {
                    // jdarith.c: WARNMS(JWRN_ARITH_BAD_CODE) + ct = -1 (magnitude
                    // overflow) — C tolerates this instead of erroring out.
                    self.error_limbo = true;
                    return Ok(0);
                }
                st_pos += 1;
            }
        }

        // Section F.1.4.4.1.2: Establish dc_context conditioning category
        let l_thresh = (1i32 << self.arith_dc_l[dc_tbl]) >> 1;
        let u_thresh = (1i32 << self.arith_dc_u[dc_tbl]) >> 1;
        if m < l_thresh {
            self.dc_context[comp_idx] = 0; // zero diff category
        } else if m > u_thresh {
            self.dc_context[comp_idx] = 12 + sign * 4; // large diff category
        } else {
            self.dc_context[comp_idx] = 4 + sign * 4; // small diff category
        }

        // Figure F.24: Decoding the magnitude bit pattern of v
        // C reference: st += 14; same bin used for all magnitude bits
        let mag_st: usize = st_pos + 14;
        let mut v = m;
        let mut bit_mask = m >> 1;
        while bit_mask != 0 {
            if self.decode(StatRef::Dc(dc_tbl, mag_st))? != 0 {
                v |= bit_mask;
            }
            bit_mask >>= 1;
        }

        // Two signed coefficients can differ by at most 65535. The
        // all-ones magnitude below would become 65536 after adding one.
        if LOSSLESS && v == 0xffff {
            self.error_limbo = true;
            return Ok(0);
        }
        v += 1; // v is 1-based
        let v = if sign != 0 { -v } else { v };

        Ok(v)
    }

    /// Decode AC coefficients for one block (sequential arithmetic).
    ///
    /// Ported from jdarith.c decode_mcu (AC section).
    /// Block output is in zigzag order (matching encoder's quantize_block output).
    pub fn decode_ac_sequential(&mut self, block: &mut [i16; 64], ac_tbl: usize) -> Result<()> {
        if self.error_limbo {
            return Ok(()); // jdarith.c: `if (entropy->ct == -1) return TRUE;`
        }
        let mut k = 1usize;
        while k <= 63 {
            // EOB decision
            let mut st = 3 * (k - 1);
            if self.decode(StatRef::Ac(ac_tbl, st))? != 0 {
                break; // EOB
            }

            // Zero-run
            while self.decode(StatRef::Ac(ac_tbl, st + 1))? == 0 {
                st += 3;
                k += 1;
                if k > 63 {
                    // jdarith.c: WARNMS(JWRN_ARITH_BAD_CODE) + ct = -1 (spectral overflow)
                    self.error_limbo = true;
                    return Ok(());
                }
            }

            // Figure F.22: Decoding the sign of v
            let sign = self.decode(StatRef::Fixed(0))?;
            // st += 2 in C (advance past EOB and zero-run bins to magnitude bin)
            let mut st_pos: usize = st + 2;

            // Figure F.23: Decoding the magnitude category of v
            let mut m: i32 = self.decode(StatRef::Ac(ac_tbl, st_pos))? as i32;
            if m != 0 && self.decode(StatRef::Ac(ac_tbl, st_pos))? != 0 {
                m <<= 1;
                let kx = self.arith_ac_k[ac_tbl] as usize;
                st_pos = if k <= kx { 189 } else { 217 };
                while self.decode(StatRef::Ac(ac_tbl, st_pos))? != 0 {
                    m <<= 1;
                    if m == 0x8000 {
                        // jdarith.c: WARNMS(JWRN_ARITH_BAD_CODE) + ct = -1 (magnitude overflow)
                        self.error_limbo = true;
                        return Ok(());
                    }
                    st_pos += 1;
                }
            }

            // Figure F.24: Decoding the magnitude bit pattern of v
            // C reference: st += 14; same bin used for all magnitude bits
            let mag_st: usize = st_pos + 14;
            let mut v = m;
            let mut bit_mask = m >> 1;
            while bit_mask != 0 {
                if self.decode(StatRef::Ac(ac_tbl, mag_st))? != 0 {
                    v |= bit_mask;
                }
                bit_mask >>= 1;
            }

            v += 1; // v is 1-based
            let v = if sign != 0 { -v } else { v };

            // Output in natural (dezigzagged) order, matching C's jpeg_natural_order
            block[ZIGZAG_ORDER[k]] = v as i16;
            k += 1;
        }

        Ok(())
    }

    /// Decode DC coefficient for progressive first scan (arithmetic).
    pub fn decode_dc_first_progressive(
        &mut self,
        block: &mut [i16; 64],
        comp_idx: usize,
        dc_tbl: usize,
        al: u8,
    ) -> Result<()> {
        if self.error_limbo {
            return Ok(()); // jdarith.c: `if (entropy->ct == -1) return TRUE;`
        }
        // Same as decode_dc_sequential but output is LEFT_SHIFT(last_dc_val, al)
        let s0 = self.dc_context[comp_idx];

        if self.decode(StatRef::Dc(dc_tbl, s0))? == 0 {
            self.dc_context[comp_idx] = 0;
            block[0] = (self.last_dc_val[comp_idx] << al) as i16;
            return Ok(());
        }

        let sign = self.decode(StatRef::Dc(dc_tbl, s0 + 1))? as usize;
        let st_base = s0 + 2 + sign;

        let mut m: i32 = self.decode(StatRef::Dc(dc_tbl, st_base))? as i32;
        let mut st_pos: usize = st_base;
        if m != 0 {
            st_pos = 20;
            while self.decode(StatRef::Dc(dc_tbl, st_pos))? != 0 {
                m <<= 1;
                if m == 0x8000 {
                    // jdarith.c: WARNMS(JWRN_ARITH_BAD_CODE) + ct = -1 (magnitude
                    // overflow) — C tolerates this instead of erroring out.
                    self.error_limbo = true;
                    return Ok(());
                }
                st_pos += 1;
            }
        }

        let l_thresh = (1i32 << self.arith_dc_l[dc_tbl]) >> 1;
        let u_thresh = (1i32 << self.arith_dc_u[dc_tbl]) >> 1;
        if m < l_thresh {
            self.dc_context[comp_idx] = 0;
        } else if m > u_thresh {
            self.dc_context[comp_idx] = 12 + sign * 4;
        } else {
            self.dc_context[comp_idx] = 4 + sign * 4;
        }

        // Figure F.24: C reference uses st += 14 from last magnitude bin
        let mag_st: usize = st_pos + 14;
        let mut v = m;
        let mut bit_mask = m >> 1;
        while bit_mask != 0 {
            if self.decode(StatRef::Dc(dc_tbl, mag_st))? != 0 {
                v |= bit_mask;
            }
            bit_mask >>= 1;
        }

        v += 1;
        let v = if sign != 0 { -v } else { v };

        self.last_dc_val[comp_idx] = (self.last_dc_val[comp_idx] + v) & 0xFFFF;
        block[0] = (self.last_dc_val[comp_idx] << al) as i16;
        Ok(())
    }

    /// Decode DC refinement for progressive (arithmetic).
    pub fn decode_dc_refine_progressive(&mut self, block: &mut [i16; 64], al: u8) -> Result<()> {
        // No error_limbo guard here: jdarith.c decode_mcu_DC_refine is the
        // one variant without the `ct == -1` check (it has no overflow path).
        let p1 = 1i16 << al;
        if self.decode(StatRef::Fixed(0))? != 0 {
            block[0] |= p1;
        }
        Ok(())
    }

    /// Decode AC first scan for progressive (arithmetic).
    pub fn decode_ac_first_progressive(
        &mut self,
        block: &mut [i16; 64],
        ac_tbl: usize,
        ss: u8,
        se: u8,
        al: u8,
    ) -> Result<()> {
        // JPEG T.81 G.1.1.1.1: AC scan requires 1 <= ss <= se <= 63. Malformed
        // input can violate either bound; rejecting here keeps the `k - 1`
        // decrement and `ZIGZAG_ORDER[k]` lookup below in range.
        if ss < 1 || se < ss || se > 63 {
            return Err(JpegError::CorruptData(format!(
                "arithmetic AC-first scan bounds: ss={} se={}",
                ss, se
            )));
        }
        if self.error_limbo {
            return Ok(()); // jdarith.c: `if (entropy->ct == -1) return TRUE;`
        }
        let mut k = ss as usize;
        while k <= se as usize {
            let mut st = 3 * (k - 1);
            if self.decode(StatRef::Ac(ac_tbl, st))? != 0 {
                break; // EOB
            }
            while self.decode(StatRef::Ac(ac_tbl, st + 1))? == 0 {
                st += 3;
                k += 1;
                if k > se as usize {
                    // jdarith.c: WARNMS(JWRN_ARITH_BAD_CODE) + ct = -1 (spectral overflow)
                    self.error_limbo = true;
                    return Ok(());
                }
            }
            let sign = self.decode(StatRef::Fixed(0))?;
            // st += 2 in C (advance to magnitude context bin)
            let mut st_pos: usize = st + 2;
            let mut m: i32 = self.decode(StatRef::Ac(ac_tbl, st_pos))? as i32;
            if m != 0 && self.decode(StatRef::Ac(ac_tbl, st_pos))? != 0 {
                m <<= 1;
                let kx = self.arith_ac_k[ac_tbl] as usize;
                st_pos = if k <= kx { 189 } else { 217 };
                while self.decode(StatRef::Ac(ac_tbl, st_pos))? != 0 {
                    m <<= 1;
                    if m == 0x8000 {
                        // jdarith.c: WARNMS(JWRN_ARITH_BAD_CODE) + ct = -1 (magnitude overflow)
                        self.error_limbo = true;
                        return Ok(());
                    }
                    st_pos += 1;
                }
            }
            // Figure F.24: C reference uses st += 14 from last magnitude bin
            let mag_st: usize = st_pos + 14;
            let mut v = m;
            let mut bit_mask = m >> 1;
            while bit_mask != 0 {
                if self.decode(StatRef::Ac(ac_tbl, mag_st))? != 0 {
                    v |= bit_mask;
                }
                bit_mask >>= 1;
            }
            v += 1;
            let v = if sign != 0 { -v } else { v };
            // Output in natural (dezigzagged) order, shifted by al
            block[ZIGZAG_ORDER[k]] = (v << al) as i16;
            k += 1;
        }
        Ok(())
    }

    /// Decode AC refinement for progressive (arithmetic).
    pub fn decode_ac_refine_progressive(
        &mut self,
        block: &mut [i16; 64],
        ac_tbl: usize,
        ss: u8,
        se: u8,
        al: u8,
    ) -> Result<()> {
        // JPEG T.81 G.1.1.1.1: AC scan requires 1 <= ss <= se <= 63. Bounds
        // must hold so the `ZIGZAG_ORDER[kex]` / `[k]` indexing stays in the
        // 64-entry zigzag table.
        if ss < 1 || se < ss || se > 63 {
            return Err(JpegError::CorruptData(format!(
                "arithmetic AC-refine scan bounds: ss={} se={}",
                ss, se
            )));
        }
        if self.error_limbo {
            return Ok(()); // jdarith.c: `if (entropy->ct == -1) return TRUE;`
        }
        let p1 = 1i16 << al;
        let m1 = (-1i16) << al;

        // Establish EOBx (previous stage end-of-block) index
        let mut kex = se as usize;
        while kex > 0 {
            if block[ZIGZAG_ORDER[kex]] != 0 {
                break;
            }
            kex -= 1;
        }

        let mut k = ss as usize;
        while k <= se as usize {
            let mut st = 3 * (k - 1);
            if k > kex && self.decode(StatRef::Ac(ac_tbl, st))? != 0 {
                break; // EOB
            }
            loop {
                let natural = ZIGZAG_ORDER[k];
                if block[natural] != 0 {
                    // Previously nonzero coefficient: read correction bit
                    if self.decode(StatRef::Ac(ac_tbl, st + 2))? != 0 {
                        if block[natural] < 0 {
                            block[natural] = block[natural].wrapping_add(m1);
                        } else {
                            block[natural] = block[natural].wrapping_add(p1);
                        }
                    }
                    break;
                }
                if self.decode(StatRef::Ac(ac_tbl, st + 1))? != 0 {
                    // Newly nonzero coefficient
                    if self.decode(StatRef::Fixed(0))? != 0 {
                        block[natural] = m1;
                    } else {
                        block[natural] = p1;
                    }
                    break;
                }
                st += 3;
                k += 1;
                if k > se as usize {
                    // jdarith.c: WARNMS(JWRN_ARITH_BAD_CODE) + ct = -1 (spectral overflow)
                    self.error_limbo = true;
                    return Ok(());
                }
            }
            k += 1;
        }
        Ok(())
    }

    /// Reading a marker early is legal in arithmetic coding. Supply
    /// zero data until the scheduled boundary (jdarith.c, arith_decode).
    /// An arithmetic scan can also end before the decoder has read ahead
    /// to the marker. Consume any remaining data using the same stuffing
    /// and fill handling as the QM coder, then check the marker itself.
    pub(crate) fn restart_lossless(&mut self, index: u8) -> Result<()> {
        while !self.unread_marker && self.pos < self.data.len() {
            self.get_byte();
        }
        if !self.unread_marker || self.pos == 0 || self.data[self.pos - 1] != 0xd0 + (index & 7) {
            return Err(crate::common::error::JpegError::CorruptData(
                "missing or out-of-order lossless arithmetic restart marker".into(),
            ));
        }
        self.process_restart();
        Ok(())
    }

    /// Skip past an FF Dn restart marker (already consumed by
    /// `get_byte`) and reset coder state for the next MCU group.
    ///
    /// Mirrors `jdarith.c::process_restart`:
    /// * arithmetic registers `c`, `a` reset to zero;
    /// * `ct = -16` so the next `arith_decode` refills `c` with two
    ///   fresh bytes after the marker;
    /// * statistics areas (DC, AC, fixed-bin) zeroed and `fixed_bin[0]`
    ///   re-initialized to 113;
    /// * DC predictors and contexts cleared for the components in the
    ///   current scan;
    /// * `unread_marker` cleared so subsequent `get_byte` calls read
    ///   real entropy bytes from the byte after the FF Dn pair.
    ///
    /// `get_byte` already advances `pos` past the marker bytes when it
    /// encounters them, so this routine does not need to skip bytes
    /// itself.
    pub fn process_restart(&mut self) {
        self.unread_marker = false;
        self.error_limbo = false;
        self.c = 0;
        self.a = 0;
        self.ct = -16;
        self.last_dc_val = [0; 4];
        self.dc_context = [0; 4];
        self.dc_stats = [[0; DC_STAT_BINS]; NUM_ARITH_TBLS];
        self.ac_stats = [[0; AC_STAT_BINS]; NUM_ARITH_TBLS];
        self.fixed_bin = [113, 0, 0, 0];
    }

    pub fn position(&self) -> usize {
        self.pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_accepts_only_representable_legacy_dc_jumps() {
        use crate::encode::arithmetic::ArithEncoder;
        for diff in [-65536, -65535, 65535, 65536] {
            let mut encoder = ArithEncoder::new(64);
            encoder.encode_dc_difference(diff, 0, 0);
            encoder.finish();
            let mut decoder = ArithDecoder::new(encoder.data(), 0);
            assert_eq!(
                decoder.decode_lossless_difference(0, 0).unwrap(),
                diff as u16
            );
            assert_eq!(decoder.error_limbo, diff.unsigned_abs() > 65535);
        }
    }

    #[test]
    fn decoder_initializes_correctly() {
        let data = [0u8; 16];
        let decoder = ArithDecoder::new(&data, 0);
        assert_eq!(decoder.a, 0);
        assert_eq!(decoder.ct, -16);
        assert_eq!(decoder.last_dc_val, [0; 4]);
    }

    /// Spec: NUM_ARITH_TBLS = 16. Accept Tb up to 15 without panicking.
    #[test]
    fn conditioning_accepts_high_table_indices() {
        let data = [0u8; 16];
        let mut decoder = ArithDecoder::new(&data, 0);
        // All 16 slots must be settable — previously silently ignored above 3.
        for tbl in 0..NUM_ARITH_TBLS {
            decoder.set_dc_conditioning(tbl, (tbl as u8) & 0x0F, ((tbl as u8) & 0x0F) + 1);
            decoder.set_ac_conditioning(tbl, ((tbl as u8) % 63) + 1);
        }
        // Spot-check a slot beyond the old 4-table limit.
        assert_eq!(decoder.arith_dc_l[10], 10);
        assert_eq!(decoder.arith_dc_u[10], 11);
        assert_eq!(decoder.arith_ac_k[12], 13);
    }

    #[test]
    fn renormalization_preserves_marker_and_stream_position() {
        for data in [
            &[0x42, 0xF9][..],
            &[0xff, 0, 0x7f],
            &[0xff, 0xff, 0xd1, 0x53],
            &[0x42, 0xff],
            &[],
        ] {
            for ct in 0..=7 {
                for shift in 0..=16 {
                    let init = || {
                        let mut d = ArithDecoder::new(data, 0);
                        if shift != 16 {
                            d.a = 0xffff >> shift;
                            d.ct = ct;
                            d.c = (d.a << ct) - 1;
                        }
                        d
                    };
                    let mut expected = init();
                    let mut actual = init();
                    // jdarith.c D.2.6, including the initial two-byte fetch.
                    while expected.a < 0x8000 {
                        expected.ct -= 1;
                        if expected.ct < 0 {
                            expected.c = (expected.c << 8) | i64::from(expected.get_byte());
                            expected.ct += 8;
                            if expected.ct < 0 {
                                expected.ct += 1;
                                if expected.ct == 0 {
                                    expected.a = 0x8000;
                                }
                            }
                        }
                        expected.a <<= 1;
                    }
                    actual.renormalize();
                    assert_eq!(actual.a, expected.a);
                    assert_eq!(actual.c, expected.c);
                    assert_eq!(actual.ct, expected.ct);
                    assert_eq!(actual.pos, expected.pos);
                    assert_eq!(actual.unread_marker, expected.unread_marker);
                }
            }
        }
    }
}

#[cfg(test)]
mod error_limbo_tests {
    use super::*;

    /// Byte pattern (found by exhaustive search) whose sequential
    /// arithmetic DC decode hits the Figure F.23 magnitude-overflow
    /// guard (`m == 0x8000`) within the first few blocks.
    fn overflow_stream() -> Vec<u8> {
        [0x9a, 0x24, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00]
            .iter()
            .cycle()
            .take(40)
            .copied()
            .collect()
    }

    /// jdarith.c parity: magnitude overflow sets the error state
    /// (`ct = -1` in C) instead of erroring out, and every subsequent
    /// decode call leaves its block untouched (P4-35).
    #[test]
    fn dc_magnitude_overflow_enters_limbo_and_decodes_nothing() {
        let data: Vec<u8> = overflow_stream();
        let mut decoder = ArithDecoder::new(&data, 0);
        let mut block = [0i16; 64];
        let mut limbo_seen: bool = false;
        for _ in 0..8 {
            decoder
                .decode_dc_sequential(&mut block, 0, 0)
                .expect("overflow must be tolerated, not an error (C WARNMS parity)");
            if decoder.error_limbo {
                limbo_seen = true;
                break;
            }
        }
        assert!(limbo_seen, "expected DC magnitude overflow in stream");

        // Post-limbo: nothing decodes, nothing errors — blocks stay as-is.
        let mut untouched = [7i16; 64];
        decoder
            .decode_dc_sequential(&mut untouched, 0, 0)
            .expect("limbo decode must be a no-op, not an error");
        decoder
            .decode_ac_sequential(&mut untouched, 0)
            .expect("limbo decode must be a no-op, not an error");
        assert_eq!(untouched, [7i16; 64]);
    }

    /// jdarith.c parity: process_restart re-initializes the coder,
    /// clearing the error state (`ct = -16`).
    #[test]
    fn restart_clears_error_limbo() {
        let data: Vec<u8> = overflow_stream();
        let mut decoder = ArithDecoder::new(&data, 0);
        let mut block = [0i16; 64];
        for _ in 0..8 {
            let _ = decoder.decode_dc_sequential(&mut block, 0, 0);
        }
        assert!(decoder.error_limbo);
        decoder.process_restart();
        assert!(!decoder.error_limbo);
    }
}

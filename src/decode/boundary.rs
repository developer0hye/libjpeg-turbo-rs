//! Marker-boundary scanning over partially buffered JPEG streams.
//!
//! Lifted verbatim from the C-ABI shim's P4-13 suspension core
//! (`crates/libjpeg-turbo-rs-capi/src/jpeglib.rs`) so the Rust-native
//! incremental reader (P4-58 / issue #357) and the C-ABI
//! `jpeg_consume_input` state machine share ONE boundary scanner
//! instead of growing parallel mechanisms (the P4-26 co-design
//! constraint). Pure functions over `&[u8]`; byte-exactness against
//! stock libjpeg's marker walk is pinned by the capi suspension tests.

/// Where a forward scan through entropy-coded data stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MarkerBoundary {
    /// A complete SOS header was found; payload starts at this offset.
    Sos(usize),
    /// EOI found; the offset is one past the marker.
    Eoi(usize),
    /// Ran out of buffered bytes; resume scanning from this offset once
    /// more input arrives (always ≤ the buffered length, and positioned
    /// so no marker byte is skipped on resume).
    NeedMore(usize),
}

/// Scan from the SOI for the first SOS marker. Returns `Some(offset)` where
/// `offset` is the first byte of entropy-coded data (one past the SOS header
/// segment), or `None` if no complete SOS is buffered yet — either more bytes
/// are needed, or the stream hits EOI first (a tables-only abbreviated
/// datastream, which has no SOS).
///
/// For data that arrives in pieces, walk on with [`scan_next_boundary`] from
/// offset 2 instead. This function starts at the SOI again each time (P4-386).
pub fn find_first_sos(bytes: &[u8]) -> Option<usize> {
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        return None; // not a JPEG SOI start
    }
    match scan_next_boundary(bytes, 2) {
        MarkerBoundary::Sos(offset) => Some(offset),
        MarkerBoundary::Eoi(_) | MarkerBoundary::NeedMore(_) => None,
    }
}

/// Scan forward from `from` for the next scan boundary. `from` is offset 2, just
/// past the SOI, for the first SOS, or lies inside entropy-coded data. Skips
/// what the marker parser skips: bytes that are no marker, stuffed `FF 00`, fill
/// `FF FF`, the markers without a length (`FF D0..D7` and `FF 01`), and whole
/// segments (DHT / DQT / DRI / APPn, in the header or between two scans). Goes on
/// behind a second SOI, which has no length either and which the parser refuses.
pub fn scan_next_boundary(bytes: &[u8], from: usize) -> MarkerBoundary {
    let n: usize = bytes.len();
    let mut i: usize = from;
    loop {
        while i < n && bytes[i] != 0xFF {
            i += 1;
        }
        if i + 1 >= n {
            return MarkerBoundary::NeedMore(i); // trailing 0xFF, need the code
        }
        let code: u8 = bytes[i + 1];
        match code {
            0x00 => i += 2,        // stuffed FF (literal 0xFF in entropy)
            0xFF => i += 1,        // fill byte; re-examine the next byte
            0xD0..=0xD7 => i += 2, // restart marker, still entropy
            0x01 | 0xD8 => i += 2, // TEM and SOI — parameterless, like RSTn
            0xD9 => return MarkerBoundary::Eoi(i + 2),
            0xDA => {
                let len_at: usize = i + 2;
                if len_at + 2 > n {
                    return MarkerBoundary::NeedMore(i);
                }
                let seg_len: usize = ((bytes[len_at] as usize) << 8) | bytes[len_at + 1] as usize;
                if seg_len < 2 {
                    return MarkerBoundary::NeedMore(i);
                }
                let seg_end: usize = len_at + seg_len;
                if seg_end > n {
                    return MarkerBoundary::NeedMore(i);
                }
                return MarkerBoundary::Sos(seg_end);
            }
            _ => {
                // Inter-scan length-bearing marker (tables/DRI/APPn).
                let len_at: usize = i + 2;
                if len_at + 2 > n {
                    return MarkerBoundary::NeedMore(i);
                }
                let seg_len: usize = ((bytes[len_at] as usize) << 8) | bytes[len_at + 1] as usize;
                if seg_len < 2 {
                    return MarkerBoundary::NeedMore(i);
                }
                let seg_end: usize = len_at + seg_len;
                if seg_end > n {
                    return MarkerBoundary::NeedMore(i);
                }
                i = seg_end;
            }
        }
    }
}

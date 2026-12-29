// libjpeg-turbo-rs: alloc prelude (no_std support, issue #356)
#[allow(unused_imports)]
use alloc::vec::Vec;
/// Huffman entropy encoding for JPEG compression.
///
/// Implements the bit-packing, byte-stuffing, and run-length encoding
/// required by the JPEG baseline sequential entropy coding specification.
/// Precomputed Huffman encoding table.
///
/// For each symbol (0..255), stores the Huffman code and its bit length.
pub struct HuffTable {
    /// Huffman code for each symbol value (MSB-aligned within the code length).
    pub ehufco: [u16; 256],
    /// Bit length of the Huffman code for each symbol value.
    pub ehufsi: [u8; 256],
}

/// Build an encoding Huffman table from JPEG-standard bits/values arrays.
///
/// `bits[0]` is unused; `bits[1]..bits[16]` give the number of codes of each length.
/// `values` lists the symbol values in order of increasing code length.
///
/// `const`, so that the Annex K tables can be expanded at compile time.
pub const fn build_huff_table(bits: &[u8; 17], values: &[u8]) -> HuffTable {
    let mut ehufco = [0u16; 256];
    let mut ehufsi = [0u8; 256];

    // Generate code sizes and codes per JPEG spec (C.2)
    let mut huffsize = [0u8; 257];
    let mut huffcode = [0u16; 257];

    // Figure C.1: generate size table
    let mut k = 0usize;
    let mut i = 1u8;
    while i <= 16 {
        let mut left = bits[i as usize];
        while left > 0 {
            huffsize[k] = i;
            k += 1;
            left -= 1;
        }
        i += 1;
    }
    huffsize[k] = 0;
    let last_k = k;

    // Figure C.2: generate code table
    let mut code: u16 = 0;
    let mut si = huffsize[0];
    k = 0;
    while huffsize[k] != 0 {
        while huffsize[k] == si {
            huffcode[k] = code;
            code += 1;
            k += 1;
        }
        code <<= 1;
        si += 1;
    }

    // Figure C.3: order codes by symbol value
    k = 0;
    while k < last_k {
        let symbol = values[k] as usize;
        ehufco[symbol] = huffcode[k];
        ehufsi[symbol] = huffsize[k];
        k += 1;
    }

    HuffTable { ehufco, ehufsi }
}

/// Bit-level writer that accumulates encoded JPEG entropy data.
///
/// Uses a C libjpeg-turbo-style 64-bit accumulator with bulk flush. Bits are
/// packed via left-shift insertion (LSB → MSB) and flushed 8 bytes at a time
/// when the accumulator fills. The flush uses a bitmask to detect 0xFF bytes,
/// enabling a branch-free fast path when no byte stuffing is needed.
///
/// The buffer is a plain `Vec<u8>` used as an arena: the hot path writes into
/// its spare capacity through a raw pointer and advances `pos`, matching C
/// libjpeg-turbo's raw-buffer approach, so no `Vec` bookkeeping is touched per
/// flush. Ownership stays with the `Vec` (P4-138 criteria 1-2) — it was
/// previously a `*mut u8` + `cap` pair with a manual `Drop`, which put the
/// allocation under two owners for the duration of every growth.
///
/// **Invariant.** Bytes `0..pos` are initialised. `buf.len()` is a
/// synchronisation point rather than the write cursor: it is brought up to
/// `pos` before transfer or reallocation, because `Vec::reserve` only
/// promises to preserve the first `len` elements — growing with a stale `len`
/// would silently discard everything encoded so far.
pub(crate) struct BitWriter {
    /// Output arena. See the invariant above for how `len` relates to `pos`.
    buf: Vec<u8>,
    /// Current write position in the buffer.
    pos: usize,
    /// 64-bit accumulator — new bits shift in from the right.
    /// When flushed, bytes are extracted MSB-first (earliest bits at top).
    put_buffer: u64,
    /// Available bits in the accumulator. Starts at 64, decrements per put_bits.
    /// Goes negative to trigger flush in put_and_flush.
    free_bits: i32,
    /// Which compilation of the x86_64 AC body every block written through
    /// this writer takes (P4-133, #464 criterion 3). Resolved from CPUID
    /// once, when the writer is built — that is once per encode operation,
    /// where the operation's plan is built, since every entropy-coded
    /// operation constructs exactly one writer — and read per block by
    /// [`HuffmanEncoder::encode_block`]. It lives on the writer rather than
    /// in a process-wide static so the choice travels with the operation
    /// that made it, and so a writer can be pinned to a lower tier.
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    ac_tier: AcTier,
}

// `Send` is now automatic: `Vec<u8>` is `Send`, so the manual `unsafe impl`
// this type used to carry is gone along with the raw pointer that needed it.
// So is `Drop` — the `Vec` deallocates itself, which is what removes the
// double-free surface entirely rather than merely closing its window.

impl BitWriter {
    /// Create a new writer with the given initial byte capacity.
    pub fn new(capacity: usize) -> Self {
        // `checked_mul`, not `saturating_mul`: saturating turns an oversized
        // request into `usize::MAX`, which is the worst possible value to hand
        // an allocator. Falling back to the caller's own figure lets the
        // normal growth path size it instead (P4-139's rule, applied here
        // because this expression sizes a memory region).
        let alloc_cap: usize = capacity.checked_mul(2).unwrap_or(capacity).max(1024);
        Self::from_prefix(Vec::with_capacity(alloc_cap))
    }

    /// Append the scan after an already serialized JPEG header.
    pub(crate) fn from_prefix(buf: Vec<u8>) -> Self {
        Self {
            pos: buf.len(),
            buf,
            put_buffer: 0,
            free_bits: 64,
            #[cfg(all(target_arch = "x86_64", feature = "simd"))]
            ac_tier: AcTier::detect(),
        }
    }

    /// Reservation for a whole sequential scan: one byte per pixel, which
    /// [`BitWriter::new`] then doubles.
    ///
    /// The figure lives here rather than being spelled out at each call site
    /// because `tests/miri_public_api.rs` re-derives it. That suite infers "the
    /// arena grew" from a scan payload longer than this reservation, so a call
    /// site that raised its own argument would leave the suite computing the
    /// old, smaller number, observing no growth and still passing — the
    /// vacuous comparison this repository keeps finding at the bottom of a
    /// green harness. One definition is one thing for
    /// `frame_and_progressive_reservations_are_what_the_miri_suite_models` to
    /// pin (rust-code-reviewer, 2026-09-09).
    ///
    /// Plain `*`, not `saturating_mul`: the product is the caller's own frame
    /// geometry, already bounded by the encode entry point's limits, and
    /// P4-139 keeps saturating arithmetic out of sizing expressions.
    pub(crate) fn for_frame(width: usize, height: usize) -> Self {
        Self::new(width * height)
    }

    /// Reservation for one progressive scan.
    ///
    /// A quarter of the frame because the progressive encoder `reset`s one
    /// writer per scan rather than building a new one, so what has to fit is a
    /// single scan's payload. Pinned alongside [`BitWriter::for_frame`] for the
    /// same reason.
    pub(crate) fn for_progressive_scan(width: usize, height: usize) -> Self {
        Self::new(width * height / 4)
    }

    /// Create a writer pinned to a specific x86_64 AC tier, or `None` if
    /// this CPU cannot execute that tier.
    ///
    /// The refusal is what keeps this safe: each elevated tier is a
    /// `#[target_feature]` compilation, and running one on a CPU without
    /// the feature is undefined behaviour, so a tier above the detected one
    /// is never installed. Tiers are nested supersets (SSE2 ⊂ BMI1+LZCNT ⊂
    /// BMI1+LZCNT+BMI2), which is why "at or below the detected tier" is
    /// the whole availability check.
    #[cfg(all(test, target_arch = "x86_64", feature = "simd"))]
    pub(crate) fn with_ac_tier(capacity: usize, ac_tier: AcTier) -> Option<Self> {
        if (ac_tier as u8) > (AcTier::detect() as u8) {
            return None;
        }
        // `new` installs the detected tier; the check above is what makes
        // replacing it with a lower one safe.
        Some(Self {
            ac_tier,
            ..Self::new(capacity)
        })
    }

    /// The x86_64 AC tier this writer resolved when it was built.
    ///
    /// The hoisted MCU paths read it once next to [`Self::begin_block`] —
    /// per MCU in `mcu.rs`'s four `encode_mcu_*` paths, per MCU row in the
    /// `baseline.rs` 4:2:0 fast path — and hand it to
    /// [`HuffmanEncoder::encode_block_hoisted`] alongside the other hoisted
    /// state.
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    #[inline(always)]
    pub(crate) fn ac_tier(&self) -> AcTier {
        self.ac_tier
    }

    /// Finish a scan and transfer the initialized bytes without copying.
    pub(crate) fn into_vec(mut self) -> Vec<u8> {
        self.flush();
        self.publish();
        self.buf
    }

    fn publish(&mut self) {
        // SAFETY: the initial prefix and all emitted bytes in 0..pos are
        // initialized. Every writer keeps pos <= capacity. After a reset,
        // pos can be smaller than len, which just truncates a Vec<u8>.
        unsafe {
            self.buf.set_len(self.pos);
        }
    }

    /// Ensure at least `additional` bytes of spare capacity, growing if needed.
    ///
    /// # Panics
    ///
    /// On capacity overflow, like `Vec` itself. `pos + additional` and
    /// `cap * 2` are influenced by the coefficient stream and both used to
    /// wrap silently — a wrapped `new_cap` asks for *less* than is needed, and
    /// the writes that follow run past the allocation (P4-138).
    fn ensure_capacity(&mut self, additional: usize) {
        let required: usize = self
            .pos
            .checked_add(additional)
            .expect("BitWriter capacity overflow");
        let cap: usize = self.buf.capacity();
        if required > cap {
            let new_cap: usize = cap.checked_mul(2).unwrap_or(required).max(required);

            // Publish the encoded bytes before growing. `Vec::reserve` only
            // promises to preserve the first `len` elements, so reallocating
            // with the stale `len` the hot path leaves behind would discard
            // everything written since the last growth.
            self.publish();

            // Infallible `Vec` growth, which P4-138 criterion 2 permits
            // alongside `try_reserve`. The fallible form would have to
            // propagate a `Result` out of every `put_bits` on the encode hot
            // path; that belongs with the encoder-wide error plumbing, not
            // here. Ownership never leaves `self.buf`, so an unwind out of
            // `reserve` simply drops one `Vec` — the double-free window this
            // item was filed for cannot be reconstructed.
            self.buf.reserve(new_cap - self.pos);
        }
    }

    /// Emit one byte with branchless JPEG 0xFF byte stuffing.
    ///
    /// # Safety
    /// Caller must ensure at least 2 bytes of spare capacity remain.
    #[inline(always)]
    unsafe fn emit_byte_unchecked(&mut self, byte: u8) {
        unsafe {
            let ptr: *mut u8 = self.buf.as_mut_ptr().add(self.pos);
            ptr.write(byte);
            ptr.add(1).write(0x00);
            let stuffed: usize = (byte == 0xFF) as usize;
            self.pos += 1 + stuffed;
        }
    }

    /// Flush all 64 bits from the accumulator to output.
    ///
    /// Uses a bitmask trick (from C libjpeg-turbo) to detect if any of the 8
    /// bytes is 0xFF. Fast path writes 8 bytes in one unaligned store; slow
    /// path falls back to per-byte stuffing.
    #[inline(always)]
    fn flush_buffer(&mut self) {
        let pb: u64 = self.put_buffer;
        // A byte B == 0xFF iff (B & 0x80) is set AND (B + 1) wraps to 0.
        // The wrapping_add propagates carries between bytes, but false positives
        // (adjacent 0xFE + carry) only trigger the slow path unnecessarily —
        // false negatives are impossible, so correctness is preserved.
        let has_ff: u64 = (pb & 0x8080_8080_8080_8080) & !(pb.wrapping_add(0x0101_0101_0101_0101));
        if has_ff == 0 {
            // Fast path: no 0xFF bytes, write 8 bytes in one shot
            unsafe {
                let ptr: *mut u8 = self.buf.as_mut_ptr().add(self.pos);
                ptr.cast::<u64>().write_unaligned(pb.to_be());
                self.pos += 8;
            }
        } else {
            // Slow path: at least one 0xFF byte needs stuffing
            let bytes: [u8; 8] = pb.to_be_bytes();
            for &b in &bytes {
                unsafe {
                    self.emit_byte_unchecked(b);
                }
            }
        }
    }

    /// Handle accumulator overflow: flush full buffer, store remaining bits.
    ///
    /// Called when free_bits goes negative (accumulator cannot hold the new code).
    /// Fills the accumulator with the MSB portion of code, flushes all 8 bytes,
    /// then stores the remaining LSB portion for subsequent writes.
    #[cold]
    #[inline(never)]
    fn put_and_flush(&mut self, code: u32, size: u8) {
        let overshoot: u32 = (-self.free_bits) as u32;
        let fits: u32 = size as u32 - overshoot;
        self.put_buffer = (self.put_buffer << fits) | ((code as u64) >> overshoot);
        // 8 data bytes + up to 8 stuffing bytes
        self.ensure_capacity(16);
        self.flush_buffer();
        self.free_bits += 64;
        // Remaining bits sit at the bottom of code; upper garbage bits will be
        // shifted out before the next flush (u64 overflow discards them).
        self.put_buffer = code as u64;
    }

    /// Emit one byte with JPEG 0xFF byte stuffing (safe version for non-hot paths).
    #[inline(always)]
    fn emit_byte(&mut self, byte: u8) {
        self.ensure_capacity(2);
        unsafe {
            self.emit_byte_unchecked(byte);
        }
    }

    /// Write `size` bits from `code` (MSB-first). Accepts up to 16 bits.
    /// Masks code to size bits before writing.
    #[inline]
    pub fn write_bits(&mut self, code: u16, size: u8) {
        debug_assert!(size > 0 && size <= 16);
        let masked: u32 = code as u32 & ((1u32 << size) - 1);
        self.put_bits(masked, size);
    }

    /// Write up to 32 pre-masked bits into the accumulator.
    ///
    /// Uses C libjpeg-turbo-style left-shift insertion: no per-call reserve,
    /// no per-call drain. Bytes are only emitted when the 64-bit buffer fills.
    ///
    /// `code` must have no set bits above position `size` (all callers
    /// pre-mask via Huffman table lookup or magnitude masking).
    #[inline(always)]
    pub fn put_bits(&mut self, code: u32, size: u8) {
        debug_assert!(size > 0 && size <= 32);
        debug_assert!(
            size == 32 || code < (1u32 << size),
            "code {code} exceeds {size} bits"
        );
        self.free_bits -= size as i32;
        if self.free_bits >= 0 {
            self.put_buffer = (self.put_buffer << size) | (code as u64);
        } else {
            self.put_and_flush(code, size);
        }
    }

    /// Drain remaining bits to output, padding the last byte with 1s.
    ///
    /// Writes all full bytes, then pads the final partial byte with 1-bits
    /// per the JPEG specification. Handles byte stuffing for all emitted bytes.
    fn drain_remaining(&mut self) {
        let used: u32 = (64 - self.free_bits) as u32;
        if used == 0 {
            return;
        }

        // Shift valid bits to MSB position for byte extraction
        let aligned: u64 = self.put_buffer << (self.free_bits as u32);
        let bytes: [u8; 8] = aligned.to_be_bytes();

        let full_bytes: u32 = used / 8;
        let partial_bits: u32 = used % 8;

        for &byte in &bytes[..full_bytes as usize] {
            self.emit_byte(byte);
        }

        if partial_bits > 0 {
            // Pad remaining bits with 1s
            let byte: u8 = bytes[full_bytes as usize] | ((1u8 << (8 - partial_bits)) - 1);
            self.emit_byte(byte);
        }

        self.put_buffer = 0;
        self.free_bits = 64;
    }

    /// Flush bits to byte boundary for restart markers.
    ///
    /// Pads remaining bits with 1s, byte-stuffs 0xFF bytes.
    /// Does NOT finalize the stream — the writer remains usable after this call.
    pub fn flush_restart(&mut self) {
        self.drain_remaining();
    }

    /// Write a raw restart marker (RST0..RST7) directly into the output.
    ///
    /// `index` is masked to 0..7. No byte stuffing is applied to the marker bytes.
    pub fn write_restart_marker(&mut self, index: u8) {
        self.ensure_capacity(2);
        unsafe {
            let ptr: *mut u8 = self.buf.as_mut_ptr().add(self.pos);
            ptr.write(0xFF);
            ptr.add(1).write(0xD0 + (index & 7));
            self.pos += 2;
        }
    }

    /// Flush the bit buffer, padding remaining bits with 1s.
    ///
    /// Per the JPEG spec, the final byte is padded with 1-bits.
    pub fn flush(&mut self) {
        self.drain_remaining();
    }

    /// Reset the writer state for reuse across progressive scans.
    ///
    /// Clears position and bit accumulator without deallocating the buffer.
    /// Avoids the cost of `BitWriter::new()` per scan by reusing the same
    /// allocation.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.put_buffer = 0;
        self.free_bits = 64;
    }

    /// Allocated capacity, for the growth tests below.
    ///
    /// `ensure_capacity`'s postcondition — capacity is at least
    /// `pos + additional` — is otherwise unobservable from outside: the only
    /// other way to check it is to write past the end and see what happens,
    /// which is the bug rather than a test for it.
    #[cfg(test)]
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Get a reference to the accumulated output bytes.
    pub fn data(&self) -> &[u8] {
        // SAFETY: buf[..pos] has been written by our emit methods.
        unsafe { core::slice::from_raw_parts(self.buf.as_ptr(), self.pos) }
    }

    /// Hoist bit-accumulator and buffer pointer to local variables.
    ///
    /// Matches C libjpeg-turbo's pattern of hoisting `put_buffer`, `free_bits`,
    /// and `buffer` to register-allocated locals for the entire encode loop.
    /// Call `end_block` to write them back.
    ///
    /// Returns (put_buffer, free_bits, buffer_pointer).
    ///
    /// # Safety
    /// Caller must ensure the buffer has enough capacity for the block's output,
    /// and must call `end_block` before any other BitWriter method.
    #[inline(always)]
    pub unsafe fn begin_block(&mut self, reserve: usize) -> (u64, i32, *mut u8) {
        unsafe {
            self.ensure_capacity(reserve);
            (
                self.put_buffer,
                self.free_bits,
                self.buf.as_mut_ptr().add(self.pos),
            )
        }
    }

    /// Write back hoisted local variables after encoding a block.
    ///
    /// # Safety
    /// `buf_ptr` must be within the allocated buffer bounds.
    #[inline(always)]
    pub unsafe fn end_block(&mut self, put_buffer: u64, free_bits: i32, buf_ptr: *mut u8) {
        unsafe {
            self.put_buffer = put_buffer;
            self.free_bits = free_bits;
            self.pos = buf_ptr.offset_from(self.buf.as_ptr()) as usize;
        }
    }
}

/// Inline bit insertion using hoisted local variables.
///
/// Equivalent to `BitWriter::put_bits` but operates on register-local `pb`/`fb`/`buf`
/// instead of struct fields, avoiding store-reload on every flush.
#[allow(dead_code)]
#[inline(always)]
pub(crate) unsafe fn local_put_bits(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    code: u32,
    size: u8,
) {
    unsafe {
        *fb -= size as i32;
        if *fb >= 0 {
            *pb = (*pb << size) | (code as u64);
        } else {
            local_put_and_flush(pb, fb, buf, code, size);
        }
    }
}

/// Handle accumulator overflow with hoisted local variables.
#[allow(dead_code)]
#[cold]
#[inline(never)]
pub(crate) unsafe fn local_put_and_flush(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    code: u32,
    size: u8,
) {
    unsafe {
        let overshoot: u32 = (-*fb) as u32;
        let fits: u32 = size as u32 - overshoot;
        *pb = (*pb << fits) | ((code as u64) >> overshoot);

        // Flush 8 bytes with 0xFF byte stuffing
        let has_ff: u64 =
            (*pb & 0x8080_8080_8080_8080) & !(*pb).wrapping_add(0x0101_0101_0101_0101);
        if has_ff == 0 {
            (*buf).cast::<u64>().write_unaligned((*pb).to_be());
            *buf = (*buf).add(8);
        } else {
            for byte in (*pb).to_be_bytes() {
                (*buf).write(byte);
                (*buf).add(1).write(0x00);
                *buf = (*buf).add(1 + (byte == 0xFF) as usize);
            }
        }

        *fb += 64;
        *pb = code as u64;
    }
}

/// Drain remaining bits from hoisted local variables, padding with 1s.
///
/// Equivalent to `BitWriter::drain_remaining` but operates on register-local
/// `pb`/`fb`/`buf`, used to finalize a progressive DC scan encoded directly
/// into an output Vec.
#[inline(always)]
pub(crate) unsafe fn local_drain_bits(pb: &mut u64, fb: &mut i32, buf: &mut *mut u8) {
    unsafe {
        let used: u32 = (64 - *fb) as u32;
        if used == 0 {
            return;
        }
        let aligned: u64 = *pb << (*fb as u32);
        let bytes: [u8; 8] = aligned.to_be_bytes();
        let full_bytes: u32 = used / 8;
        let partial_bits: u32 = used % 8;
        for &byte in &bytes[..full_bytes as usize] {
            (*buf).write(byte);
            (*buf).add(1).write(0x00);
            *buf = (*buf).add(1 + (byte == 0xFF) as usize);
        }
        if partial_bits > 0 {
            let byte: u8 = bytes[full_bytes as usize] | ((1u8 << (8 - partial_bits)) - 1);
            (*buf).write(byte);
            (*buf).add(1).write(0x00);
            *buf = (*buf).add(1 + (byte == 0xFF) as usize);
        }
        *pb = 0;
        *fb = 64;
    }
}

/// For a coder that writes a part of the scan on its own, as
/// [`huffman_batch`](super::huffman_batch) does.
#[cfg(any(
    test,
    all(target_arch = "aarch64", target_endian = "little", feature = "simd")
))]
impl BitWriter {
    /// The accumulator and how many of its low bits (0..=64) are not written
    /// yet. The coder continues from there and hands back what it wrote with
    /// [`Self::append_coded`].
    pub(crate) fn pending_bits(&self) -> (u64, u32) {
        (self.put_buffer, (64 - self.free_bits) as u32)
    }

    /// Append entropy-coded bytes, stuffing a zero behind every 0xFF, and
    /// continue with the low `bits` bits of `put_buffer` pending.
    ///
    /// `coded` begins with the bits that [`Self::pending_bits`] returned.
    pub(crate) fn append_coded(&mut self, mut coded: &[u8], put_buffer: u64, bits: u32) {
        debug_assert!(bits <= 64);
        // Growth policy as for every other write; stuffing at most doubles.
        self.ensure_capacity(
            coded
                .len()
                .checked_mul(2)
                .expect("BitWriter capacity overflow"),
        );
        self.publish();
        while let Some(at) = position_of_ff(coded) {
            let (head, tail): (&[u8], &[u8]) = coded.split_at(at + 1);
            self.buf.extend_from_slice(head);
            self.buf.push(0x00);
            coded = tail;
        }
        self.buf.extend_from_slice(coded);
        self.pos = self.buf.len();
        self.put_buffer = put_buffer;
        self.free_bits = 64 - bits as i32;
    }
}

/// Index of the first 0xFF in `bytes`.
#[cfg(any(
    test,
    all(target_arch = "aarch64", target_endian = "little", feature = "simd")
))]
fn position_of_ff(bytes: &[u8]) -> Option<usize> {
    const LOW: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    let mut words: core::slice::ChunksExact<'_, u8> = bytes.chunks_exact(8);
    let mut at: usize = 0;
    for word in &mut words {
        let inverted: u64 = !u64::from_le_bytes(word.try_into().expect("eight bytes"));
        // The top bit of a byte is set where `inverted` is zero there. Unlike
        // the shorter test in `flush_buffer` this one has no false positives.
        let found: u64 = !(((inverted & LOW) + LOW) | inverted | LOW);
        if found != 0 {
            return Some(at + found.trailing_zeros() as usize / 8);
        }
        at += 8;
    }
    let rest: &[u8] = words.remainder();
    rest.iter().position(|&byte| byte == 0xFF).map(|k| at + k)
}

/// Huffman encoder for JPEG 8x8 blocks.
///
/// Encodes DC and AC coefficients using the standard JPEG entropy coding scheme.
pub struct HuffmanEncoder;

impl HuffmanEncoder {
    /// Encode one 8x8 block of quantized coefficients.
    ///
    /// `coeffs_zigzag` contains 64 quantized DCT coefficients in zigzag order.
    /// `prev_dc` is the DC value of the previous block (updated after encoding).
    /// `dc_table` and `ac_table` are the Huffman tables for this component.
    pub(crate) fn encode_block(
        writer: &mut BitWriter,
        coeffs_zigzag: &[i16; 64],
        prev_dc: &mut i16,
        dc_table: &HuffTable,
        ac_table: &HuffTable,
    ) {
        #[cfg(all(target_arch = "aarch64", feature = "simd"))]
        {
            // Hoist put_buffer/free_bits/buf to registers for entire block.
            // 512 bytes worst-case: DC (4) + 63 AC × max 26 bits ≈ 205 bytes + stuffing.
            // SAFETY: NEON is mandatory on aarch64 (ARMv8).
            unsafe {
                let (mut pb, mut fb, mut buf) = writer.begin_block(512);

                // --- DC coefficient (differential coding) ---
                // Valid 8-bit JPEG restricts DC to ±1024 so the diff fits
                // in i16. For 12-bit and malformed inputs the diff can
                // overflow; `encode_dc_value` already handles the modular
                // result the same way the C encoder does, so use
                // wrapping_sub to keep the subtraction panic-free.
                let dc: i16 = coeffs_zigzag[0];
                let diff: i16 = dc.wrapping_sub(*prev_dc);
                *prev_dc = dc;

                let (magnitude_bits, category) = encode_dc_value(diff);
                let huff_code: u32 = dc_table.ehufco[category as usize] as u32;
                let huff_size: u8 = dc_table.ehufsi[category as usize];
                let mag_masked: u32 = magnitude_bits as u32 & ((1u32 << category) - 1);
                let combined: u32 = (huff_code << category) | mag_masked;
                local_put_bits(&mut pb, &mut fb, &mut buf, combined, huff_size + category);

                // --- AC coefficients ---
                encode_ac_neon_local(&mut pb, &mut fb, &mut buf, coeffs_zigzag, ac_table);

                writer.end_block(pb, fb, buf);
            };
        }

        #[cfg(not(all(target_arch = "aarch64", feature = "simd")))]
        {
            // Hoist put_buffer/free_bits/buf to registers for entire block,
            // matching the aarch64 path. Avoids store-reload on every flush.
            // The AC tier is the writer's, resolved when the writer was
            // built; read it once here with the rest of the hoisted state.
            #[cfg(all(target_arch = "x86_64", feature = "simd"))]
            let ac_tier: AcTier = writer.ac_tier();
            // SAFETY: begin_block/end_block contract upheld — no other BitWriter
            // methods called between them. SSE2 is only used for bitmap
            // construction (available on all x86_64 CPUs).
            unsafe {
                let (mut pb, mut fb, mut buf) = writer.begin_block(512);

                // --- DC coefficient (differential coding) ---
                // Valid 8-bit JPEG restricts DC to ±1024 so the diff fits
                // in i16. For 12-bit and malformed inputs the diff can
                // overflow; `encode_dc_value` already handles the modular
                // result the same way the C encoder does, so use
                // wrapping_sub to keep the subtraction panic-free.
                let dc: i16 = coeffs_zigzag[0];
                let diff: i16 = dc.wrapping_sub(*prev_dc);
                *prev_dc = dc;

                let (magnitude_bits, category) = encode_dc_value(diff);
                let huff_code: u32 = dc_table.ehufco[category as usize] as u32;
                let huff_size: u8 = dc_table.ehufsi[category as usize];
                let mag_masked: u32 = magnitude_bits as u32 & ((1u32 << category) - 1);
                let combined: u32 = (huff_code << category) | mag_masked;
                local_put_bits(&mut pb, &mut fb, &mut buf, combined, huff_size + category);

                // --- AC coefficients ---
                #[cfg(all(target_arch = "x86_64", feature = "simd"))]
                {
                    // Same tier dispatch as `encode_block_hoisted`. Each arm
                    // records itself under `cfg(test)` so the tests see the
                    // arm taken, not the value matched on.
                    match ac_tier {
                        AcTier::Bmi1LzcntBmi2 => {
                            #[cfg(test)]
                            LAST_AC_TIER.with(|taken| taken.set(Some(AcTier::Bmi1LzcntBmi2)));
                            encode_ac_x86_64_bmi1_lzcnt_bmi2(
                                &mut pb,
                                &mut fb,
                                &mut buf,
                                coeffs_zigzag,
                                ac_table,
                            )
                        }
                        AcTier::Bmi1Lzcnt => {
                            #[cfg(test)]
                            LAST_AC_TIER.with(|taken| taken.set(Some(AcTier::Bmi1Lzcnt)));
                            encode_ac_x86_64_bmi1_lzcnt(
                                &mut pb,
                                &mut fb,
                                &mut buf,
                                coeffs_zigzag,
                                ac_table,
                            )
                        }
                        AcTier::Sse2 => {
                            #[cfg(test)]
                            LAST_AC_TIER.with(|taken| taken.set(Some(AcTier::Sse2)));
                            encode_ac_x86_64(&mut pb, &mut fb, &mut buf, coeffs_zigzag, ac_table)
                        }
                    }
                }
                #[cfg(all(
                    not(target_arch = "x86_64"),
                    target_arch = "wasm32",
                    feature = "simd",
                    target_feature = "simd128"
                ))]
                {
                    encode_ac_wasm_local(&mut pb, &mut fb, &mut buf, coeffs_zigzag, ac_table);
                }
                #[cfg(not(any(
                    all(target_arch = "x86_64", feature = "simd"),
                    all(target_arch = "wasm32", feature = "simd", target_feature = "simd128")
                )))]
                {
                    encode_ac_scalar_local(&mut pb, &mut fb, &mut buf, coeffs_zigzag, ac_table);
                }

                writer.end_block(pb, fb, buf);
            }
        }
    }

    /// Encode a block using already-hoisted BitWriter state.
    ///
    /// Avoids the begin_block/end_block overhead, allowing MCU-level hoisting
    /// where one begin/end pair covers all blocks in the MCU (or, in the
    /// `baseline.rs` 4:2:0 fast path, in the MCU row). `ac_tier` is part of
    /// that hoisted state: the caller reads it from the same writer
    /// ([`BitWriter::ac_tier`]) once, next to `begin_block`, so the tier the
    /// writer resolved when the operation was planned is what every block
    /// under that begin/end pair takes.
    ///
    /// # Safety
    /// `pb`, `fb`, `buf` must be valid hoisted state from `BitWriter::begin_block`,
    /// and `ac_tier` must be the tier of that same writer — a writer only
    /// ever holds a tier this CPU was detected to support.
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_block_hoisted(
        pb: &mut u64,
        fb: &mut i32,
        buf: &mut *mut u8,
        ac_tier: AcTier,
        coeffs_zigzag: &[i16; 64],
        prev_dc: &mut i16,
        dc_table: &HuffTable,
        ac_table: &HuffTable,
    ) {
        unsafe {
            let dc: i16 = coeffs_zigzag[0];
            // Adversarial / corrupt input can produce a quantized DC pair whose
            // difference exceeds i16 range. Use wrapping_sub to match the bit
            // pattern Huffman category encoding expects (and the existing
            // baseline-encoder convention at lines 559 / 597); silent overflow
            // in release stayed silent only by luck and panicked under fuzz.
            let diff: i16 = dc.wrapping_sub(*prev_dc);
            *prev_dc = dc;

            let (magnitude_bits, category) = encode_dc_value(diff);
            let huff_code: u32 = dc_table.ehufco[category as usize] as u32;
            let huff_size: u8 = dc_table.ehufsi[category as usize];
            let mag_masked: u32 = magnitude_bits as u32 & ((1u32 << category) - 1);
            let combined: u32 = (huff_code << category) | mag_masked;
            local_put_bits(pb, fb, buf, combined, huff_size + category);

            // Runtime dispatch across three compilations of the same AC body:
            // one match on the writer's tier and one direct call per block.
            // The elevated paths skip the inner indirect call that wrapping
            // `encode_ac_corrected_lsb` would otherwise impose, so the
            // TZCNT + BLSR savings (BMI1/LZCNT, P4-8) and the SHLX-family
            // shifts in the inlined bit packer (BMI2, P4-133 / #464) flow
            // through without offsetting overhead. Each arm records itself
            // under `cfg(test)` so the tests see the arm taken.
            match ac_tier {
                AcTier::Bmi1LzcntBmi2 => {
                    #[cfg(test)]
                    LAST_AC_TIER.with(|taken| taken.set(Some(AcTier::Bmi1LzcntBmi2)));
                    encode_ac_x86_64_bmi1_lzcnt_bmi2(pb, fb, buf, coeffs_zigzag, ac_table)
                }
                AcTier::Bmi1Lzcnt => {
                    #[cfg(test)]
                    LAST_AC_TIER.with(|taken| taken.set(Some(AcTier::Bmi1Lzcnt)));
                    encode_ac_x86_64_bmi1_lzcnt(pb, fb, buf, coeffs_zigzag, ac_table)
                }
                AcTier::Sse2 => {
                    #[cfg(test)]
                    LAST_AC_TIER.with(|taken| taken.set(Some(AcTier::Sse2)));
                    encode_ac_x86_64(pb, fb, buf, coeffs_zigzag, ac_table)
                }
            }
        }
    }

    /// Encode a single DC difference value (for lossless JPEG).
    ///
    /// Writes the Huffman code for the category, then the magnitude bits.
    /// Category 16 is special per ITU-T T.81: only the Huffman code is
    /// written, with no extra bits (always represents 32768/-32768).
    pub(crate) fn encode_dc_only(writer: &mut BitWriter, diff: i16, dc_table: &HuffTable) {
        let (magnitude_bits, category) = encode_dc_value(diff);
        writer.write_bits(
            dc_table.ehufco[category as usize],
            dc_table.ehufsi[category as usize],
        );
        if category > 0 && category < 16 {
            writer.write_bits(magnitude_bits, category);
        }
    }
}

/// Which compilation of the x86_64 AC body a block takes.
///
/// The three tiers are one `#[inline(always)]` body re-emitted under three
/// `target_feature` contexts (P4-8 added `bmi1,lzcnt`; P4-133 / #464 added
/// `bmi2` for the `SHLX`-family shifts in the inlined bit packer). A
/// [`BitWriter`] resolves its tier from CPUID when it is built and carries
/// it for the operation; nothing here is process-wide. The discriminants
/// order the tiers as nested supersets, which
/// [`BitWriter::with_ac_tier`] relies on.
#[cfg(all(target_arch = "x86_64", feature = "simd"))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum AcTier {
    /// SSE2 only — the x86_64 baseline.
    Sse2 = 1,
    /// BMI1 + LZCNT: TZCNT/BLSR in the bitmap walk.
    Bmi1Lzcnt = 2,
    /// BMI1 + LZCNT + BMI2: the above plus SHLX/SHRX in the bit packer.
    Bmi1LzcntBmi2 = 3,
}

// Test-only observation point for the dispatch (P4-133, #464 criterion 3).
// The three tiers emit identical bytes, so output alone cannot show which
// body a block took; each dispatch arm records itself here (the arm taken,
// not the value matched on), per thread so parallel tests do not see each
// other. `cfg(test)` only — the shipped library carries nothing.
#[cfg(all(test, target_arch = "x86_64", feature = "simd"))]
std::thread_local! {
    pub(crate) static LAST_AC_TIER: core::cell::Cell<Option<AcTier>> =
        const { core::cell::Cell::new(None) };
}

#[cfg(all(target_arch = "x86_64", feature = "simd"))]
impl AcTier {
    /// The tier this CPU takes. Three `is_x86_feature_detected!` probes,
    /// which is why it runs once per [`BitWriter`] and never per block —
    /// the probes were of the same order as the 1.3–2.9 % BMI2 win they
    /// unlock.
    ///
    /// BMI2 does not imply BMI1/LZCNT architecturally (a VM can expose one
    /// without the others), and BLSR faults without BMI1, so all three are
    /// checked; a CPU with BMI1+LZCNT but not BMI2 (AMD Piledriver /
    /// Steamroller) keeps the middle tier.
    pub(crate) fn detect() -> AcTier {
        let has_bmi1_lzcnt: bool = crate::cpu_has!("bmi1") && crate::cpu_has!("lzcnt");
        if has_bmi1_lzcnt && crate::cpu_has!("bmi2") {
            AcTier::Bmi1LzcntBmi2
        } else if has_bmi1_lzcnt {
            AcTier::Bmi1Lzcnt
        } else {
            AcTier::Sse2
        }
    }
}

/// x86_64 AC coefficient encoding with SSE2 bitmap + sign pre-computation.
///
/// Matches C libjpeg-turbo's `jchuff-sse2.asm` design: interleaves sign
/// correction (`pcmpgtw`/`paddw`) with zero detection (`pcmpeqw`/`packsswb`/
/// `pmovmskb`) during bitmap construction. The sign-corrected values are stored
/// in a stack-local `t[64]` array, eliminating per-coefficient scalar sign
/// correction (shift + add) in the emit loop.
///
/// Cost: 3 extra SSE2 ops per chunk (24 total) during bitmap construction.
/// Savings: 2 scalar ops per non-zero AC coefficient in the emit loop.
///
/// # Safety
/// `pb`, `fb`, `buf` must be valid hoisted state from `BitWriter::begin_block`.
#[cfg(all(target_arch = "x86_64", feature = "simd"))]
#[inline(always)]
unsafe fn encode_ac_x86_64_body(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    coeffs_zigzag: &[i16; 64],
    ac_table: &HuffTable,
) {
    unsafe {
        use core::arch::x86_64::*;

        let mut bitmap: u64 = 0;
        let zeros: __m128i = _mm_setzero_si128();
        let mut t = [0i16; 64];

        // Build non-zero bitmap + pre-compute sign-corrected coefficients using SSE2.
        // Matches C libjpeg-turbo jchuff-sse2.asm: interleave pcmpgtw/paddw (sign
        // correction) with pcmpeqw/packsswb/pmovmskb (zero detection) so the sign
        // correction fills pipeline bubbles in the bitmap loop (nearly free).
        // LSB-first layout: bit 0 = position 0 (DC), bit 63 = position 63.
        for chunk in 0..8u32 {
            let offset: usize = (chunk * 8) as usize;
            let row: __m128i =
                _mm_loadu_si128(coeffs_zigzag.as_ptr().add(offset) as *const __m128i);

            // Sign correction: ones' complement for negatives, identity for non-negatives.
            // corrected[i] = row[i] + (row[i] < 0 ? -1 : 0)
            let sign_mask: __m128i = _mm_cmpgt_epi16(zeros, row);
            let corrected: __m128i = _mm_add_epi16(row, sign_mask);
            _mm_storeu_si128(t.as_mut_ptr().add(offset) as *mut __m128i, corrected);

            // Zero detection for bitmap (use original row — zero detection is
            // equivalent on corrected, but matching C's ordering is cleaner)
            let eq: __m128i = _mm_cmpeq_epi16(row, zeros);
            let packed: __m128i = _mm_packs_epi16(eq, zeros);
            let mask: u8 = _mm_movemask_epi8(packed) as u8;
            bitmap |= (!mask as u64) << (chunk * 8);
        }

        // Clear DC bit (position 0) — we only care about AC positions 1..63
        bitmap &= !1u64;

        if bitmap == 0 {
            local_put_bits(
                pb,
                fb,
                buf,
                ac_table.ehufco[0x00] as u32,
                ac_table.ehufsi[0x00],
            );
            return;
        }

        encode_ac_corrected_lsb(pb, fb, buf, &t, bitmap, ac_table);
    }
}

/// Default x86_64 entry point — SSE2 baseline (no BMI1/LZCNT).
///
/// Wraps the `#[inline(always)]` body so callers always have one stable
/// indirect symbol regardless of whether an elevated `_bmi1_lzcnt` /
/// `_bmi1_lzcnt_bmi2` variant is dispatched.
#[cfg(all(target_arch = "x86_64", feature = "simd"))]
unsafe fn encode_ac_x86_64(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    coeffs_zigzag: &[i16; 64],
    ac_table: &HuffTable,
) {
    unsafe { encode_ac_x86_64_body(pb, fb, buf, coeffs_zigzag, ac_table) }
}

/// BMI1 + LZCNT-elevated entry point. Re-compiles the same body under those
/// target features so the inlined `bitmap.trailing_zeros()` and
/// `bitmap & (bitmap - 1)` inside `encode_ac_corrected_lsb` emit TZCNT + BLSR
/// instead of BSF + MOV/SUB/AND.
///
/// `encode_ac_x86_64_body` is `#[inline(always)]`, so its full call tree
/// (including the `#[inline(always)]` `encode_ac_corrected_lsb`) is inlined
/// here under the `bmi1,lzcnt` context. The dispatchers in `encode_block` and
/// `encode_block_hoisted` select between this function, the BMI2 tier below
/// and the default one once per block on the writer's [`AcTier`] — which
/// CPUID resolved once, when the operation's `BitWriter` was built — with
/// no inner indirect call inside the hot loop.
///
/// # Safety
/// CPU must support BMI1 + LZCNT (a `BitWriter` holds this tier only when
/// both were detected).
#[cfg(all(target_arch = "x86_64", feature = "simd"))]
#[target_feature(enable = "bmi1,lzcnt")]
unsafe fn encode_ac_x86_64_bmi1_lzcnt(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    coeffs_zigzag: &[i16; 64],
    ac_table: &HuffTable,
) {
    unsafe { encode_ac_x86_64_body(pb, fb, buf, coeffs_zigzag, ac_table) }
}

/// BMI1 + LZCNT + BMI2-elevated entry point (P4-133, #464).
///
/// The 2026-09-08 portable-vs-native A/B found `+bmi2` alone worth 1.3–2.9 %
/// of the whole 1080p encode on Zen 3 and Zen 4 — not PEXT/PDEP, which
/// nothing here uses, but the `SHLX`/`SHRX` variable shifts the compiler
/// emits for `local_put_bits` once BMI2 is in the feature context. That
/// packer is inlined into this body, so the third compilation reaches them
/// from a baseline build; the middle tier stays for CPUs that have BMI1 and
/// LZCNT without BMI2.
///
/// # Safety
/// CPU must support BMI1 + LZCNT + BMI2 (a `BitWriter` holds this tier only
/// when all three were detected).
#[cfg(all(target_arch = "x86_64", feature = "simd"))]
#[target_feature(enable = "bmi1,lzcnt,bmi2")]
unsafe fn encode_ac_x86_64_bmi1_lzcnt_bmi2(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    coeffs_zigzag: &[i16; 64],
    ac_table: &HuffTable,
) {
    unsafe { encode_ac_x86_64_body(pb, fb, buf, coeffs_zigzag, ac_table) }
}

/// AC emit loop with pre-loaded table pointers and minimal live variables.
///
/// Superseded by `encode_ac_corrected_lsb` for the x86_64 path, which uses
/// pre-computed sign-corrected coefficients. Kept for reference/fallback.
///
/// # Safety
/// `pb`, `fb`, `buf` must be valid hoisted state.
#[cfg(all(target_arch = "x86_64", feature = "simd"))]
#[allow(dead_code)]
unsafe fn encode_ac_sparse_lsb(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    coeffs_zigzag: &[i16; 64],
    mut bitmap: u64,
    ac_table: &HuffTable,
) {
    unsafe {
        let ehufco: *const u16 = ac_table.ehufco.as_ptr();
        let ehufsi: *const u8 = ac_table.ehufsi.as_ptr();
        let coeffs: *const i16 = coeffs_zigzag.as_ptr();

        let mut prev_pos: u32 = 0;
        while bitmap != 0 {
            let pos: u32 = bitmap.trailing_zeros();
            let run: u32 = pos - prev_pos - 1;
            prev_pos = pos;

            // Emit ZRL for long runs
            let mut r: u32 = run;
            while r >= 16 {
                local_put_bits(pb, fb, buf, *ehufco.add(0xF0) as u32, *ehufsi.add(0xF0));
                r -= 16;
            }

            // Load coefficient, use NBITS table + branchless complement
            let ac: i16 = *coeffs.add(pos as usize);
            let nbits: u32 = *JPEG_NBITS.as_ptr().add(ac as u16 as usize) as u32;
            let sign: i16 = ac >> 15;
            let mag: u32 = (ac.wrapping_add(sign) as u16 as u32) & ((1u32 << nbits) - 1);

            // Emit combined Huffman code + magnitude
            let symbol: u32 = (r << 4) | nbits;
            let huff_code: u32 = *ehufco.add(symbol as usize) as u32;
            let huff_size: u32 = *ehufsi.add(symbol as usize) as u32;
            local_put_bits(
                pb,
                fb,
                buf,
                (huff_code << nbits) | mag,
                (huff_size + nbits) as u8,
            );

            bitmap &= bitmap - 1;
        }

        if prev_pos < 63 {
            local_put_bits(pb, fb, buf, *ehufco.add(0x00) as u32, *ehufsi.add(0x00));
        }
    }
}

/// AC emit loop using pre-computed sign-corrected coefficients.
///
/// Reads from the `t[64]` array (ones' complement for negatives) populated
/// by `encode_ac_x86_64` during the SSE2 bitmap construction pass.
/// Uses `JPEG_NBITS_CORRECTED` table which maps corrected values directly
/// to bit categories, matching C libjpeg-turbo's negative-indexed
/// `jpeg_nbits_table` semantics.
///
/// Compared to `encode_ac_sparse_lsb`, this eliminates 2 scalar ops per
/// non-zero coefficient (arithmetic shift + wrapping_add for sign correction).
///
/// # Safety
/// `pb`, `fb`, `buf` must be valid hoisted state.
#[cfg(all(target_arch = "x86_64", feature = "simd"))]
#[inline(always)]
unsafe fn encode_ac_corrected_lsb(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    t: &[i16; 64],
    mut bitmap: u64,
    ac_table: &HuffTable,
) {
    unsafe {
        let ehufco: *const u16 = ac_table.ehufco.as_ptr();
        let ehufsi: *const u8 = ac_table.ehufsi.as_ptr();
        let tp: *const i16 = t.as_ptr();

        let mut prev_pos: u32 = 0;
        while bitmap != 0 {
            let pos: u32 = bitmap.trailing_zeros();
            let run: u32 = pos - prev_pos - 1;
            prev_pos = pos;

            // Emit ZRL for long runs
            let mut r: u32 = run;
            while r >= 16 {
                local_put_bits(pb, fb, buf, *ehufco.add(0xF0) as u32, *ehufsi.add(0xF0));
                r -= 16;
            }

            // Load sign-corrected coefficient — no scalar sign correction needed.
            // For negative originals: t[i] = original + (-1) = ones' complement.
            // For non-negative: t[i] = original (unchanged).
            let corrected: i16 = *tp.add(pos as usize);
            let nbits: u32 = *JPEG_NBITS_CORRECTED.as_ptr().add(corrected as u16 as usize) as u32;
            let mag: u32 = (corrected as u16 as u32) & ((1u32 << nbits) - 1);

            // Emit combined Huffman code + magnitude
            let symbol: u32 = (r << 4) | nbits;
            let huff_code: u32 = *ehufco.add(symbol as usize) as u32;
            let huff_size: u32 = *ehufsi.add(symbol as usize) as u32;
            local_put_bits(
                pb,
                fb,
                buf,
                (huff_code << nbits) | mag,
                (huff_size + nbits) as u8,
            );

            bitmap &= bitmap - 1;
        }

        if prev_pos < 63 {
            local_put_bits(pb, fb, buf, *ehufco.add(0x00) as u32, *ehufsi.add(0x00));
        }
    }
}

/// Sparse AC path (MSB-first bitmap): compute nbits/diff on demand.
///
/// Used by aarch64 NEON path when <=8 AC coefficients are non-zero.
///
/// # Safety
/// `pb`, `fb`, `buf` must be valid hoisted state.
#[cfg(all(target_arch = "aarch64", feature = "simd"))]
#[inline(always)]
unsafe fn encode_ac_sparse_local(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    coeffs_zigzag: &[i16; 64],
    mut bitmap: u64,
    ac_table: &HuffTable,
) {
    unsafe {
        let mut pos: u32 = 1;
        while bitmap != 0 {
            let lz: u32 = bitmap.leading_zeros();
            pos += lz;
            bitmap <<= lz;

            let ac: i16 = *coeffs_zigzag.get_unchecked(pos as usize);
            let (magnitude_bits, nbits) = encode_ac_value(ac);
            let mag_masked: u32 = magnitude_bits as u32 & ((1u32 << nbits) - 1);

            let mut run: u32 = lz;
            while run >= 16 {
                local_put_bits(
                    pb,
                    fb,
                    buf,
                    ac_table.ehufco[0xF0] as u32,
                    ac_table.ehufsi[0xF0],
                );
                run -= 16;
            }

            let symbol: usize = ((run as usize) << 4) | (nbits as usize);
            let huff_code: u32 = ac_table.ehufco[symbol] as u32;
            let huff_size: u8 = ac_table.ehufsi[symbol];
            let combined: u32 = (huff_code << nbits) | mag_masked;
            local_put_bits(pb, fb, buf, combined, huff_size + nbits);

            pos += 1;
            bitmap <<= 1;
        }

        if pos <= 63 {
            local_put_bits(
                pb,
                fb,
                buf,
                ac_table.ehufco[0x00] as u32,
                ac_table.ehufsi[0x00],
            );
        }
    }
}

/// Scalar AC encoding with hoisted local variables (non-aarch64, non-x86_64 fallback).
///
/// # Safety
/// `pb`, `fb`, `buf` must be valid hoisted state.
#[cfg(not(any(
    all(target_arch = "aarch64", feature = "simd"),
    all(target_arch = "x86_64", feature = "simd"),
    all(target_arch = "wasm32", feature = "simd", target_feature = "simd128")
)))]
unsafe fn encode_ac_scalar_local(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    coeffs_zigzag: &[i16; 64],
    ac_table: &HuffTable,
) {
    unsafe {
        let mut bitmap: u64 = 0;
        for k in 1u32..64 {
            if *coeffs_zigzag.get_unchecked(k as usize) != 0 {
                bitmap |= 1u64 << (64 - k);
            }
        }

        if bitmap == 0 {
            local_put_bits(
                pb,
                fb,
                buf,
                ac_table.ehufco[0x00] as u32,
                ac_table.ehufsi[0x00],
            );
            return;
        }

        let mut pos: u32 = 1;
        while bitmap != 0 {
            let lz: u32 = bitmap.leading_zeros();
            pos += lz;
            bitmap <<= lz;

            let ac: i16 = *coeffs_zigzag.get_unchecked(pos as usize);
            let (magnitude_bits, nbits) = encode_ac_value(ac);
            let mag_masked: u32 = magnitude_bits as u32 & ((1u32 << nbits) - 1);

            let mut run: u32 = lz;
            while run >= 16 {
                local_put_bits(
                    pb,
                    fb,
                    buf,
                    ac_table.ehufco[0xF0] as u32,
                    ac_table.ehufsi[0xF0],
                );
                run -= 16;
            }

            let symbol: usize = ((run as usize) << 4) | (nbits as usize);
            let huff_code: u32 = ac_table.ehufco[symbol] as u32;
            let huff_size: u8 = ac_table.ehufsi[symbol];
            let combined: u32 = (huff_code << nbits) | mag_masked;
            local_put_bits(pb, fb, buf, combined, huff_size + nbits);

            pos += 1;
            bitmap <<= 1;
        }

        if pos <= 63 {
            local_put_bits(
                pb,
                fb,
                buf,
                ac_table.ehufco[0x00] as u32,
                ac_table.ehufsi[0x00],
            );
        }
    }
}

/// WASM simd128-accelerated AC coefficient encoding using hoisted local variables.
///
/// Uses `i16x8_ne` + `i16x8_bitmask` to build the non-zero coefficient bitmap
/// vectorially (8 SIMD ops instead of 63 scalar comparisons), then runs the
/// same Huffman emit loop as the scalar path.
///
/// # Safety
/// Requires simd128. `pb`, `fb`, `buf` must be valid hoisted state from
/// `BitWriter::begin_block`.
#[cfg(all(target_arch = "wasm32", feature = "simd", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn encode_ac_wasm_local(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    coeffs_zigzag: &[i16; 64],
    ac_table: &HuffTable,
) {
    unsafe {
        use core::arch::wasm32::*;

        let zero: v128 = i16x8_splat(0);
        let mut bitmap: u64 = 0;

        // Build non-zero bitmap: 8 chunks of 8 i16 = 64 coefficients
        for chunk in 0..8u32 {
            let offset: usize = (chunk * 8) as usize;
            let row: v128 = v128_load(coeffs_zigzag.as_ptr().add(offset) as *const v128);
            let ne: v128 = i16x8_ne(row, zero);
            // i16x8_bitmask returns lane 0 as bit 0 (LSB), but we need lane 0
            // as bit 7 (MSB) to match the scalar bitmap layout where earlier
            // coefficients occupy higher bit positions.
            let bits: u8 = i16x8_bitmask(ne).reverse_bits();
            bitmap |= (bits as u64) << (56 - chunk * 8);
        }

        // Shift left 1 to remove DC bit (we only care about AC positions 1..63)
        bitmap <<= 1;

        if bitmap == 0 {
            local_put_bits(
                pb,
                fb,
                buf,
                ac_table.ehufco[0x00] as u32,
                ac_table.ehufsi[0x00],
            );
            return;
        }

        // Huffman emit loop (same as scalar path)
        let mut pos: u32 = 1;
        while bitmap != 0 {
            let lz: u32 = bitmap.leading_zeros();
            pos += lz;
            bitmap <<= lz;

            let ac: i16 = *coeffs_zigzag.get_unchecked(pos as usize);
            let (magnitude_bits, nbits) = encode_ac_value(ac);
            let mag_masked: u32 = magnitude_bits as u32 & ((1u32 << nbits) - 1);

            let mut run: u32 = lz;
            while run >= 16 {
                local_put_bits(
                    pb,
                    fb,
                    buf,
                    ac_table.ehufco[0xF0] as u32,
                    ac_table.ehufsi[0xF0],
                );
                run -= 16;
            }

            let symbol: usize = ((run as usize) << 4) | (nbits as usize);
            let huff_code: u32 = ac_table.ehufco[symbol] as u32;
            let huff_size: u8 = ac_table.ehufsi[symbol];
            let combined: u32 = (huff_code << nbits) | mag_masked;
            local_put_bits(pb, fb, buf, combined, huff_size + nbits);

            pos += 1;
            bitmap <<= 1;
        }

        if pos <= 63 {
            local_put_bits(
                pb,
                fb,
                buf,
                ac_table.ehufco[0x00] as u32,
                ac_table.ehufsi[0x00],
            );
        }
    }
}

/// NEON-accelerated AC coefficient encoding using hoisted local variables.
///
/// Pre-computes nbits (category) and diff (magnitude) arrays for all 64
/// coefficients using vectorized CLZ and XOR, builds the non-zero bitmap
/// with NEON compare+narrow+pairwise-add, then runs the Huffman loop using
/// register-local `pb`/`fb`/`buf` (matching C libjpeg-turbo's jchuff-neon.c).
///
/// # Safety
/// Requires aarch64 NEON (mandatory on ARMv8). `pb`, `fb`, `buf` must be
/// valid hoisted state from `BitWriter::begin_block`.
#[cfg(all(target_arch = "aarch64", feature = "simd"))]
#[target_feature(enable = "neon")]
unsafe fn encode_ac_neon_local(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    coeffs_zigzag: &[i16; 64],
    ac_table: &HuffTable,
) {
    unsafe {
        use core::arch::aarch64::*;

        let mut bitmap: u64 = 0;

        let zero: int16x8_t = vdupq_n_s16(0);
        let weights: uint8x8_t = vcreate_u8(0x0102_0408_1020_4080_u64);

        for chunk in 0..8u32 {
            let offset: usize = (chunk * 8) as usize;
            let row: int16x8_t = vld1q_s16(coeffs_zigzag.as_ptr().add(offset));

            // Non-zero bitmap: compare, narrow to u8, AND with bit weights, sum
            let ne: uint16x8_t = vmvnq_u16(vceqq_s16(row, zero));
            let narrow: uint8x8_t = vmovn_u16(ne);
            let masked: uint8x8_t = vand_u8(narrow, weights);
            let byte: u8 = vaddv_u8(masked);
            bitmap |= (byte as u64) << (56 - chunk * 8);
        }

        // Shift left 1 to remove DC bit (we only care about AC positions 1..63)
        bitmap <<= 1;

        if bitmap == 0 {
            local_put_bits(
                pb,
                fb,
                buf,
                ac_table.ehufco[0x00] as u32,
                ac_table.ehufsi[0x00],
            );
            return;
        }

        if bitmap.count_ones() <= 8 {
            encode_ac_sparse_local(pb, fb, buf, coeffs_zigzag, bitmap, ac_table);
            return;
        }

        encode_ac_dense_neon_local(pb, fb, buf, coeffs_zigzag, bitmap, ac_table);
    }
}

/// Dense NEON AC path: pre-compute nbits and masked diff for every coefficient.
#[cfg(all(target_arch = "aarch64", feature = "simd"))]
#[target_feature(enable = "neon")]
unsafe fn encode_ac_dense_neon_local(
    pb: &mut u64,
    fb: &mut i32,
    buf: &mut *mut u8,
    coeffs_zigzag: &[i16; 64],
    mut bitmap: u64,
    ac_table: &HuffTable,
) {
    unsafe {
        use core::arch::aarch64::*;

        let mut block_nbits = [0u8; 64];
        let mut block_diff = [0u16; 64];
        let sixteen: int16x8_t = vdupq_n_s16(16);

        for chunk in 0..8u32 {
            let offset: usize = (chunk * 8) as usize;
            let row: int16x8_t = vld1q_s16(coeffs_zigzag.as_ptr().add(offset));

            let abs_row: int16x8_t = vabsq_s16(row);
            let lz: int16x8_t = vclzq_s16(abs_row);
            let nbits_s16: int16x8_t = vsubq_s16(sixteen, lz);
            let nbits_u8: uint8x8_t = vmovn_u16(vreinterpretq_u16_s16(nbits_s16));
            vst1_u8(block_nbits.as_mut_ptr().add(offset), nbits_u8);

            let sign: uint16x8_t = vreinterpretq_u16_s16(vshrq_n_s16::<15>(row));
            let mask: uint16x8_t = vshlq_u16(sign, vnegq_s16(lz));
            let diff: uint16x8_t = veorq_u16(vreinterpretq_u16_s16(abs_row), mask);
            vst1q_u16(block_diff.as_mut_ptr().add(offset), diff);
        }

        let mut pos: u32 = 1;
        while bitmap != 0 {
            let lz: u32 = bitmap.leading_zeros();
            pos += lz;

            let nbits: u8 = *block_nbits.get_unchecked(pos as usize);
            let diff: u32 = *block_diff.get_unchecked(pos as usize) as u32;

            let mut run: u32 = lz;
            while run >= 16 {
                local_put_bits(
                    pb,
                    fb,
                    buf,
                    ac_table.ehufco[0xF0] as u32,
                    ac_table.ehufsi[0xF0],
                );
                run -= 16;
            }

            let symbol: usize = ((run as usize) << 4) | (nbits as usize);
            let huff_code: u32 = ac_table.ehufco[symbol] as u32;
            let huff_size: u8 = ac_table.ehufsi[symbol];
            let combined: u32 = (huff_code << nbits) | diff;
            local_put_bits(pb, fb, buf, combined, huff_size + nbits);

            pos += 1;
            bitmap <<= lz;
            bitmap <<= 1;
        }

        if pos <= 63 {
            local_put_bits(
                pb,
                fb,
                buf,
                ac_table.ehufco[0x00] as u32,
                ac_table.ehufsi[0x00],
            );
        }
    }
}

/// JPEG NBITS lookup table: maps coefficient value to bit category.
///
/// 65536 entries (i16 range). Indexed by `(value as u16) as usize`.
/// Matches C libjpeg-turbo's `jpeg_nbits_table` used in `jchuff-sse2.asm`.
/// For value v: `JPEG_NBITS[v as u16] = ceil(log2(|v| + 1))`.
static JPEG_NBITS: [u8; 65536] = {
    let mut table = [0u8; 65536];
    let mut i: i32 = 0;
    while i < 65536 {
        let v: i16 = i as i16;
        let abs_v: u16 = if v < 0 {
            (v.wrapping_neg()) as u16
        } else {
            v as u16
        };
        table[i as usize] = if abs_v == 0 {
            0
        } else {
            (16 - abs_v.leading_zeros()) as u8
        };
        i += 1;
    }
    table
};

/// NBITS table for sign-corrected (ones' complement) coefficients.
///
/// Used by the SSE2 Huffman encoding path where sign correction is
/// pre-computed during bitmap construction (`pcmpgtw` + `paddw`).
///
/// For corrected value c:
/// - c >= 0: same as `JPEG_NBITS[c]` (identity, no correction applied)
/// - c < 0: `JPEG_NBITS_CORRECTED[c as u16] = JPEG_NBITS[(!c) as u16]`
///   because `!c` (bitwise NOT) recovers `abs(original) - 1` which maps
///   to the same bit category as `abs(original)`.
///
/// This matches C libjpeg-turbo's `jpeg_nbits_table` negative-indexed
/// semantics: `NBITS(-x) = NBITS(x-1)` for x >= 1.
#[allow(dead_code)] // Used by x86_64 encode path + tests; dead on other arches
static JPEG_NBITS_CORRECTED: [u8; 65536] = {
    let mut table = [0u8; 65536];
    let mut i: i32 = 0;
    while i < 65536 {
        let c: i16 = i as i16;
        // For negative corrected values, recover abs(original) via bitwise NOT.
        // corrected = original + (original < 0 ? -1 : 0)
        // => original = corrected + 1 for negatives
        // => abs(original) = -(corrected + 1) = !corrected (in two's complement)
        let abs_original: u16 = if c < 0 { (!c) as u16 } else { c as u16 };
        table[i as usize] = if abs_original == 0 {
            0
        } else {
            (16 - abs_original.leading_zeros()) as u8
        };
        i += 1;
    }
    table
};

/// Compute the category and magnitude bits for a DC difference value.
///
/// Returns (magnitude_bits, category) where category is 0..11.
/// Fully branchless: uses arithmetic shift for sign and NBITS table for category.
#[inline(always)]
fn encode_dc_value(diff: i16) -> (u16, u8) {
    let category: u8 = JPEG_NBITS[diff as u16 as usize];
    let sign: i16 = diff >> 15;
    let magnitude_bits: u16 = (diff.wrapping_add(sign)) as u16;
    (magnitude_bits, category)
}

/// Compute the category and magnitude bits for an AC coefficient value.
///
/// Returns (magnitude_bits, size) where size is 1..10.
/// Only called for non-zero values in the bitmap zero-skip loop.
#[allow(dead_code)]
#[inline(always)]
fn encode_ac_value(value: i16) -> (u16, u8) {
    let abs_val: u16 = value.unsigned_abs();
    let size: u8 = (16 - abs_val.leading_zeros()) as u8;
    let sign: i16 = value >> 15;
    let magnitude_bits: u16 = (value.wrapping_add(sign)) as u16;
    (magnitude_bits, size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encode::tables::*;

    #[test]
    fn owned_entropy_output_keeps_prefix_and_stuffs_only_scan_bytes() {
        let mut writer = BitWriter::from_prefix(vec![0xff, 0xda, 0x00, 0x08]);
        let mut expected = vec![0xff, 0xda, 0x00, 0x08];
        for _ in 0..173 {
            writer.put_bits(0xff, 8);
            expected.extend_from_slice(&[0xff, 0]);
        }
        // Flush an unaligned tail through the same stuffing path.
        writer.put_bits(0b111, 3);
        expected.extend_from_slice(&[0xff, 0]);
        assert_eq!(writer.into_vec(), expected);
    }

    #[test]
    fn owned_entropy_output_publishes_only_bytes_after_a_reset() {
        let mut writer = BitWriter::from_prefix(vec![0x5a; 120]);
        writer.reset();
        writer.put_bits(0x23, 8);
        assert_eq!(writer.into_vec(), [0x23]);
    }

    #[test]
    fn appended_codes_are_stuffed_like_single_bytes() {
        // Every byte is 0xFF, 0x00 or one bit off, so each word of eight has
        // its own pattern, and all lengths up to four words end differently.
        let bytes = [0xFF, 0xFE, 0x7F, 0x00, 0x80, 0xFF, 0xEF, 0x01];
        let mut state: u32 = 1;
        for length in (0..33usize)
            .cycle()
            .take(if cfg!(miri) { 66 } else { 3300 })
        {
            let coded: Vec<u8> = (0..length)
                .map(|_| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    bytes[(state >> 29) as usize]
                })
                .collect();
            let (mut writer, mut expected) = (BitWriter::new(0), BitWriter::new(0));
            writer.append_coded(&coded, 0b101, 3);
            for &byte in &coded {
                expected.put_bits(byte as u32, 8);
            }
            expected.put_bits(0b101, 3);
            writer.flush();
            expected.flush();
            assert_eq!(writer.into_vec(), expected.into_vec(), "{coded:02x?}");
        }
    }

    /// Both figures `tests/miri_public_api.rs` re-derives, pinned where they
    /// are defined.
    ///
    /// That suite infers "the arena must have grown" from a scan payload
    /// longer than the reservation an encode starts with, and it computes that
    /// reservation itself: the multiplier (`2 *`, floored at 1024) from
    /// [`BitWriter::new`] and the argument from
    /// [`BitWriter::for_frame`] / [`BitWriter::for_progressive_scan`]. Raising
    /// either would leave the integration test comparing a real payload against
    /// a stale, smaller number — observing no growth and still passing, which
    /// is the vacuous comparison that suite exists to avoid
    /// (rust-code-reviewer, 2026-09-09).
    ///
    /// `assert_eq!`, not `>=`: a *larger* reservation than the test-side copy
    /// expects is exactly the direction that goes vacuous.
    ///
    /// In this module rather than in `bitwriter_unwind_tests`, which is
    /// `#[cfg(panic = "unwind")]` — `tests/miri_public_api.rs` runs on the
    /// `wasm32-wasip1` leg too, where `panic = "abort"` would have compiled the
    /// pin out and left exactly that leg unpinned (`docs-drift-auditor`,
    /// 2026-09-09).
    #[test]
    fn new_reserves_double_the_request_floored_at_1024() {
        assert_eq!(BitWriter::new(1024).capacity(), 2048);
        assert_eq!(BitWriter::new(576).capacity(), 1152);
        assert_eq!(BitWriter::new(16).capacity(), 1024);
    }

    /// The two reservations the encoders actually start from — the second
    /// input of that same inference.
    #[test]
    fn frame_and_progressive_reservations_are_what_the_miri_suite_models() {
        // 32x32 baseline: `SIDE * SIDE` pixels, doubled.
        assert_eq!(BitWriter::for_frame(32, 32).capacity(), 2048);
        // 48x48 progressive: a quarter of the frame, doubled.
        assert_eq!(BitWriter::for_progressive_scan(48, 48).capacity(), 1152);
    }

    fn encode_block_reference(
        coeffs: &[i16; 64],
        prev_dc: &mut i16,
        dc_table: &HuffTable,
        ac_table: &HuffTable,
    ) -> Vec<u8> {
        let mut writer = BitWriter::new(256);

        let dc: i16 = coeffs[0];
        // wrapping_sub: see lines 559/597 for rationale (adversarial DC pairs
        // can exceed i16 range; wrap matches the baseline-encoder convention).
        let diff: i16 = dc.wrapping_sub(*prev_dc);
        *prev_dc = dc;

        let (magnitude_bits, category) = encode_dc_value(diff);
        writer.write_bits(
            dc_table.ehufco[category as usize],
            dc_table.ehufsi[category as usize],
        );
        if category > 0 {
            writer.write_bits(magnitude_bits, category);
        }

        let mut run: usize = 0;
        for &ac in &coeffs[1..] {
            if ac == 0 {
                run += 1;
                continue;
            }

            while run >= 16 {
                writer.write_bits(ac_table.ehufco[0xF0], ac_table.ehufsi[0xF0]);
                run -= 16;
            }

            let (magnitude_bits, nbits) = encode_ac_value(ac);
            let symbol: usize = (run << 4) | (nbits as usize);
            writer.write_bits(ac_table.ehufco[symbol], ac_table.ehufsi[symbol]);
            writer.write_bits(magnitude_bits, nbits);
            run = 0;
        }

        if run > 0 {
            writer.write_bits(ac_table.ehufco[0x00], ac_table.ehufsi[0x00]);
        }

        writer.flush();
        writer.data().to_vec()
    }

    #[test]
    fn build_dc_luminance_table() {
        let table = build_huff_table(&DC_LUMINANCE_BITS, &DC_LUMINANCE_VALUES);
        // Category 0 should have a 2-bit code (from bits[2]=1)
        assert_eq!(table.ehufsi[0], 2);
        // All 12 symbols should have non-zero sizes
        for i in 0..12 {
            assert!(table.ehufsi[i] > 0, "symbol {i} should have non-zero size");
        }
    }

    #[test]
    fn build_ac_luminance_table() {
        let table = build_huff_table(&AC_LUMINANCE_BITS, &AC_LUMINANCE_VALUES);
        // EOB (0x00) should have a code
        assert!(table.ehufsi[0x00] > 0, "EOB should have a code");
        // ZRL (0xF0) should have a code
        assert!(table.ehufsi[0xF0] > 0, "ZRL should have a code");
    }

    #[test]
    fn encode_dc_zero() {
        let (bits, cat) = encode_dc_value(0);
        assert_eq!(cat, 0);
        assert_eq!(bits, 0);
    }

    #[test]
    fn encode_dc_positive() {
        let (bits, cat) = encode_dc_value(5);
        assert_eq!(cat, 3); // 5 fits in 3 bits
        assert_eq!(bits, 5);
    }

    #[test]
    fn encode_dc_negative() {
        let (bits, cat) = encode_dc_value(-5);
        assert_eq!(cat, 3);
        // -5 -> one's complement in 3 bits: -5 - 1 = -6, as u16 = 0xFFFA
        // But only 3 bits are used: 0xFFFA & 0x7 = 2 (which is 010 binary)
        // Actually the magnitude_bits is the raw u16 value; the caller writes only `cat` bits
        assert_eq!(bits, (-5i16 - 1) as u16);
    }

    #[test]
    fn encode_dc_one() {
        let (bits, cat) = encode_dc_value(1);
        assert_eq!(cat, 1);
        assert_eq!(bits, 1);
    }

    #[test]
    fn encode_dc_minus_one() {
        let (bits, cat) = encode_dc_value(-1);
        assert_eq!(cat, 1);
        // -1 - 1 = -2 as u16 = 0xFFFE, bottom 1 bit = 0
        assert_eq!(bits & 1, 0);
    }

    #[test]
    fn encode_ac_positive() {
        let (bits, size) = encode_ac_value(11);
        assert_eq!(size, 4);
        assert_eq!(bits, 11);
    }

    #[test]
    fn encode_ac_negative() {
        let (bits, size) = encode_ac_value(-11);
        assert_eq!(size, 4);
        assert_eq!(bits, (-12i16) as u16);
        assert_eq!(bits & 0x0F, 0x04);
    }

    #[test]
    fn bit_writer_byte_stuffing() {
        let mut writer = BitWriter::new(16);
        // Write 0xFF as 8 bits
        writer.write_bits(0xFF, 8);
        writer.flush();
        // Should produce [0xFF, 0x00] (byte stuffing)
        assert!(writer.data().len() >= 2);
        assert_eq!(writer.data()[0], 0xFF);
        assert_eq!(writer.data()[1], 0x00);
    }

    #[test]
    fn bit_writer_flush_pads_with_ones() {
        let mut writer = BitWriter::new(16);
        // Write 3 bits: 101 (5)
        writer.write_bits(0b101, 3);
        writer.flush();
        // Should produce 1 byte: 101_11111 = 0xBF
        assert_eq!(writer.data().len(), 1);
        assert_eq!(writer.data()[0], 0xBF);
    }

    #[test]
    fn encode_all_zero_block() {
        let dc_table = build_huff_table(&DC_LUMINANCE_BITS, &DC_LUMINANCE_VALUES);
        let ac_table = build_huff_table(&AC_LUMINANCE_BITS, &AC_LUMINANCE_VALUES);
        let mut writer = BitWriter::new(256);
        let coeffs = [0i16; 64];
        let mut prev_dc: i16 = 0;

        HuffmanEncoder::encode_block(&mut writer, &coeffs, &mut prev_dc, &dc_table, &ac_table);
        writer.flush();

        // Should encode DC category 0 + EOB, producing a small number of bytes
        assert!(!writer.data().is_empty());
        assert!(writer.data().len() < 10);
    }

    #[test]
    fn encode_block_updates_prev_dc() {
        let dc_table = build_huff_table(&DC_LUMINANCE_BITS, &DC_LUMINANCE_VALUES);
        let ac_table = build_huff_table(&AC_LUMINANCE_BITS, &AC_LUMINANCE_VALUES);
        let mut writer = BitWriter::new(256);
        let mut coeffs = [0i16; 64];
        coeffs[0] = 42;
        let mut prev_dc: i16 = 0;

        HuffmanEncoder::encode_block(&mut writer, &coeffs, &mut prev_dc, &dc_table, &ac_table);
        assert_eq!(prev_dc, 42);
    }

    #[test]
    fn encode_block_sparse_ac_matches_reference() {
        let dc_table = build_huff_table(&DC_LUMINANCE_BITS, &DC_LUMINANCE_VALUES);
        let ac_table = build_huff_table(&AC_LUMINANCE_BITS, &AC_LUMINANCE_VALUES);
        let mut coeffs = [0i16; 64];
        coeffs[0] = 17;
        coeffs[3] = -3;
        coeffs[20] = 2;
        coeffs[37] = -1;
        coeffs[63] = 1;

        let mut ref_prev_dc: i16 = -5;
        let expected = encode_block_reference(&coeffs, &mut ref_prev_dc, &dc_table, &ac_table);

        let mut writer = BitWriter::new(256);
        let mut prev_dc: i16 = -5;
        HuffmanEncoder::encode_block(&mut writer, &coeffs, &mut prev_dc, &dc_table, &ac_table);
        writer.flush();

        assert_eq!(writer.data(), expected.as_slice());
        assert_eq!(prev_dc, ref_prev_dc);
    }

    #[test]
    fn encode_block_dense_ac_matches_reference() {
        let dc_table = build_huff_table(&DC_LUMINANCE_BITS, &DC_LUMINANCE_VALUES);
        let ac_table = build_huff_table(&AC_LUMINANCE_BITS, &AC_LUMINANCE_VALUES);
        let mut coeffs = [0i16; 64];
        coeffs[0] = -23;
        for (idx, value) in [1, -2, 3, -4, 5, -6, 7, -8, 9].into_iter().enumerate() {
            coeffs[idx + 1] = value;
        }

        let mut ref_prev_dc: i16 = 9;
        let expected = encode_block_reference(&coeffs, &mut ref_prev_dc, &dc_table, &ac_table);

        let mut writer = BitWriter::new(256);
        let mut prev_dc: i16 = 9;
        HuffmanEncoder::encode_block(&mut writer, &coeffs, &mut prev_dc, &dc_table, &ac_table);
        writer.flush();

        assert_eq!(writer.data(), expected.as_slice());
        assert_eq!(prev_dc, ref_prev_dc);
    }

    #[test]
    fn bit_writer_multiple_writes() {
        let mut writer = BitWriter::new(16);
        // Write 8 bits of 0xAB, then 8 bits of 0xCD
        writer.write_bits(0xAB, 8);
        writer.write_bits(0xCD, 8);
        writer.flush();
        assert!(writer.data().len() >= 2);
        assert_eq!(writer.data()[0], 0xAB);
        assert_eq!(writer.data()[1], 0xCD);
    }

    /// Verify JPEG_NBITS_CORRECTED gives the same category as JPEG_NBITS
    /// for all sign-corrected values.
    ///
    /// For every possible original i16 value v:
    ///   corrected = v + (v < 0 ? -1 : 0)
    ///   JPEG_NBITS_CORRECTED[corrected as u16] must == JPEG_NBITS[v as u16]
    #[test]
    fn nbits_corrected_table_matches_standard() {
        for i in 0..65536u32 {
            let v: i16 = i as i16;
            // Skip i16::MIN: sign correction wraps (-32768 + (-1) = 32767),
            // colliding with positive 32767. Never occurs in JPEG — max
            // coefficient magnitude is 2047 (8-bit) or 32767 (12-bit).
            if v == i16::MIN {
                continue;
            }
            let sign: i16 = v >> 15; // -1 if negative, 0 if non-negative
            let corrected: i16 = v.wrapping_add(sign);

            let standard_nbits: u8 = JPEG_NBITS[v as u16 as usize];
            let corrected_nbits: u8 = JPEG_NBITS_CORRECTED[corrected as u16 as usize];

            assert_eq!(
                corrected_nbits, standard_nbits,
                "mismatch for v={v}: standard NBITS[{v} as u16 = {}] = {standard_nbits}, \
                 corrected NBITS[{corrected} as u16 = {}] = {corrected_nbits}",
                v as u16, corrected as u16,
            );
        }
    }

    /// Verify that sign-corrected magnitude extraction produces identical
    /// results to the original scalar approach for all possible i16 values.
    #[test]
    fn corrected_magnitude_matches_scalar() {
        for i in 1..65536u32 {
            let v: i16 = i as i16;
            // Skip 0 (never emitted as AC) and i16::MIN (wrapping edge case,
            // never occurs in JPEG — see nbits_corrected_table_matches_standard).
            if v == 0 || v == i16::MIN {
                continue;
            }

            // Scalar approach (current sparse path)
            let nbits_scalar: u32 = JPEG_NBITS[v as u16 as usize] as u32;
            let sign: i16 = v >> 15;
            let mag_scalar: u32 =
                (v.wrapping_add(sign) as u16 as u32) & ((1u32 << nbits_scalar) - 1);

            // Corrected approach (new path)
            let corrected: i16 = v.wrapping_add(sign);
            let nbits_corr: u32 = JPEG_NBITS_CORRECTED[corrected as u16 as usize] as u32;
            let mag_corr: u32 = (corrected as u16 as u32) & ((1u32 << nbits_corr) - 1);

            assert_eq!(nbits_corr, nbits_scalar, "nbits mismatch for v={v}");
            assert_eq!(
                mag_corr, mag_scalar,
                "magnitude mismatch for v={v}: scalar={mag_scalar}, corrected={mag_corr}"
            );
        }
    }

    /// P4-133 (#464) criterion 3 for the Huffman loop: the AC tier is
    /// resolved from CPUID once per encode operation — when the operation's
    /// `BitWriter` is built — and carried on that writer, not in a
    /// process-wide static. The resolved tier must be the uncached CPU
    /// answer, and a writer built for a lower tier keeps it, which is what
    /// distinguishes per-writer state from a global.
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    #[test]
    fn x86_64_bit_writer_resolves_ac_tier_at_construction_and_matches_detection() {
        let detected: AcTier = AcTier::detect();
        let expected: AcTier = if crate::cpu_has!("bmi1") && crate::cpu_has!("lzcnt") {
            if crate::cpu_has!("bmi2") {
                AcTier::Bmi1LzcntBmi2
            } else {
                AcTier::Bmi1Lzcnt
            }
        } else {
            AcTier::Sse2
        };
        assert_eq!(detected, expected, "detect() disagrees with the CPU");

        let writer = BitWriter::new(16);
        assert_eq!(
            writer.ac_tier(),
            detected,
            "a new writer carries the detected tier"
        );
        let another = BitWriter::new(4096);
        assert_eq!(
            another.ac_tier(),
            detected,
            "every writer resolves to the same tier"
        );

        // The baseline is always available and a writer built for it keeps
        // it — the tier is the writer's, not a global the CPU overrides.
        let baseline = BitWriter::with_ac_tier(16, AcTier::Sse2)
            .expect("the SSE2 tier exists on every x86_64 CPU");
        assert_eq!(baseline.ac_tier(), AcTier::Sse2);
        assert_eq!(
            BitWriter::new(16).ac_tier(),
            detected,
            "building a baseline writer must not change what later writers resolve"
        );

        // A tier the CPU cannot execute is refused rather than installed:
        // running a `target_feature` body without the feature is UB.
        let above_detected: Option<AcTier> = match detected {
            AcTier::Sse2 => Some(AcTier::Bmi1Lzcnt),
            AcTier::Bmi1Lzcnt => Some(AcTier::Bmi1LzcntBmi2),
            AcTier::Bmi1LzcntBmi2 => None,
        };
        match above_detected {
            Some(tier) => assert!(
                BitWriter::with_ac_tier(16, tier).is_none(),
                "{tier:?} is above this CPU's {detected:?} and must be refused"
            ),
            None => eprintln!("NOTE: this CPU has every tier; nothing to refuse"),
        }
    }

    /// The blocks the writer-tier dispatch tests encode: EOB-only, sparse,
    /// dense, and a ZRL run ending in a category-10 magnitude.
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    fn writer_tier_dispatch_blocks() -> Vec<[i16; 64]> {
        let mut blocks: Vec<[i16; 64]> = Vec::new();
        blocks.push([0i16; 64]);
        let mut sparse: [i16; 64] = [0i16; 64];
        sparse[0] = 17;
        sparse[3] = -3;
        sparse[20] = 2;
        sparse[37] = -1;
        sparse[63] = 1;
        blocks.push(sparse);
        let mut dense: [i16; 64] = [0i16; 64];
        dense[0] = -23;
        for (idx, value) in [1, -2, 3, -4, 5, -6, 7, -8, 9].into_iter().enumerate() {
            dense[idx + 1] = value;
        }
        blocks.push(dense);
        let mut zrl: [i16; 64] = [0i16; 64];
        zrl[0] = 5;
        zrl[40] = -1023;
        zrl[63] = 1;
        blocks.push(zrl);
        blocks
    }

    /// P4-133 (#464): `HuffmanEncoder::encode_block` dispatches on the tier
    /// its writer carries — observed through `LAST_AC_TIER`, because the
    /// three tiers emit identical bytes and output alone cannot tell "took
    /// SSE2 because the writer said so" from "took BMI2 because the CPU has
    /// it". On a BMI2 host the SSE2-pinned writer fails this the moment the
    /// dispatch goes back to reading the CPU. The bytes are also held to the
    /// reference encoder at every tier the CPU can run; on a CPU without
    /// BMI1/LZCNT only the SSE2 tier runs and both checks still apply.
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    #[test]
    fn x86_64_encode_block_dispatches_on_the_writer_tier() {
        let dc_table = build_huff_table(&DC_LUMINANCE_BITS, &DC_LUMINANCE_VALUES);
        let ac_table = build_huff_table(&AC_LUMINANCE_BITS, &AC_LUMINANCE_VALUES);
        let blocks: Vec<[i16; 64]> = writer_tier_dispatch_blocks();

        // The reference pads each block to a byte boundary, so it is
        // compared block by block; the DC predictor still runs across the
        // sequence on both sides.
        let mut ref_prev_dc: i16 = -5;
        let expected: Vec<Vec<u8>> = blocks
            .iter()
            .map(|block| encode_block_reference(block, &mut ref_prev_dc, &dc_table, &ac_table))
            .collect();

        let detected: AcTier = AcTier::detect();
        let mut exercised: Vec<AcTier> = Vec::new();
        for tier in [AcTier::Sse2, AcTier::Bmi1Lzcnt, AcTier::Bmi1LzcntBmi2] {
            if BitWriter::with_ac_tier(512, tier).is_none() {
                continue;
            }
            let mut prev_dc: i16 = -5;
            for (block_index, block) in blocks.iter().enumerate() {
                let mut writer = BitWriter::with_ac_tier(512, tier)
                    .expect("the tier was constructible a moment ago");
                assert_eq!(writer.ac_tier(), tier);
                LAST_AC_TIER.with(|taken| taken.set(None));
                HuffmanEncoder::encode_block(
                    &mut writer,
                    block,
                    &mut prev_dc,
                    &dc_table,
                    &ac_table,
                );
                assert_eq!(
                    LAST_AC_TIER.with(|taken| taken.get()),
                    Some(tier),
                    "block {block_index}: the dispatch took a tier other than the writer's {tier:?}"
                );
                writer.flush();
                assert_eq!(
                    writer.data(),
                    expected[block_index].as_slice(),
                    "block {block_index}: tier {tier:?} diverged from the reference encoder"
                );
            }
            assert_eq!(prev_dc, ref_prev_dc);
            exercised.push(tier);
        }
        assert!(
            exercised.contains(&AcTier::Sse2),
            "the SSE2 tier exists on every x86_64 CPU"
        );
        assert!(
            exercised.contains(&detected),
            "the detected tier {detected:?} must be constructible"
        );
        eprintln!("tiers exercised through encode_block: {exercised:?}");
    }

    /// P4-133 (#464): the hoisted entry takes the tier it is handed, which
    /// the MCU loops read from the writer next to `begin_block`. Same
    /// observation as the `encode_block` test, through
    /// `encode_block_hoisted`, at every tier the CPU can run.
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    #[test]
    fn x86_64_encode_block_hoisted_takes_the_writer_tier_it_is_handed() {
        let dc_table = build_huff_table(&DC_LUMINANCE_BITS, &DC_LUMINANCE_VALUES);
        let ac_table = build_huff_table(&AC_LUMINANCE_BITS, &AC_LUMINANCE_VALUES);
        let blocks: Vec<[i16; 64]> = writer_tier_dispatch_blocks();
        let mut ref_prev_dc: i16 = 3;
        let expected: Vec<Vec<u8>> = blocks
            .iter()
            .map(|block| encode_block_reference(block, &mut ref_prev_dc, &dc_table, &ac_table))
            .collect();

        let mut exercised: Vec<AcTier> = Vec::new();
        for tier in [AcTier::Sse2, AcTier::Bmi1Lzcnt, AcTier::Bmi1LzcntBmi2] {
            if BitWriter::with_ac_tier(512, tier).is_none() {
                continue;
            }
            let mut prev_dc: i16 = 3;
            for (block_index, block) in blocks.iter().enumerate() {
                let mut writer = BitWriter::with_ac_tier(512, tier)
                    .expect("the tier was constructible a moment ago");
                // As the MCU loops do: the tier is read from the writer
                // before `begin_block`, then travels with the hoisted state.
                let ac_tier: AcTier = writer.ac_tier();
                LAST_AC_TIER.with(|taken| taken.set(None));
                // SAFETY: begin_block/end_block bracket one hoisted call with
                // no other BitWriter method in between, and `ac_tier` is this
                // writer's own tier, which `with_ac_tier` refused to set above
                // what the CPU supports.
                unsafe {
                    let (mut pb, mut fb, mut buf) = writer.begin_block(512);
                    HuffmanEncoder::encode_block_hoisted(
                        &mut pb,
                        &mut fb,
                        &mut buf,
                        ac_tier,
                        block,
                        &mut prev_dc,
                        &dc_table,
                        &ac_table,
                    );
                    writer.end_block(pb, fb, buf);
                }
                assert_eq!(
                    LAST_AC_TIER.with(|taken| taken.get()),
                    Some(tier),
                    "block {block_index}: the hoisted dispatch took a tier other than {tier:?}"
                );
                writer.flush();
                assert_eq!(
                    writer.data(),
                    expected[block_index].as_slice(),
                    "block {block_index}: tier {tier:?} diverged from the reference encoder"
                );
            }
            assert_eq!(prev_dc, ref_prev_dc);
            exercised.push(tier);
        }
        assert!(
            exercised.contains(&AcTier::Sse2),
            "the SSE2 tier exists on every x86_64 CPU"
        );
        assert!(
            exercised.contains(&AcTier::detect()),
            "the detected tier must be constructible"
        );
        eprintln!("tiers exercised through encode_block_hoisted: {exercised:?}");
    }

    /// P4-133 (#464): the Huffman AC loop has three x86_64 tiers — SSE2,
    /// BMI1+LZCNT, and BMI1+LZCNT+BMI2 — that are the *same* body compiled
    /// under different `target_feature` contexts. They must emit identical
    /// bytes for every block shape the emit loop distinguishes: EOB-only,
    /// sparse, dense, ZRL runs (16+ zeros before a non-zero), a trailing
    /// coefficient at position 63 (no EOB), and category-10 magnitudes.
    #[cfg(all(target_arch = "x86_64", feature = "simd"))]
    #[test]
    fn x86_64_ac_kernel_tiers_emit_identical_bytes() {
        let ac_table = build_huff_table(&AC_LUMINANCE_BITS, &AC_LUMINANCE_VALUES);

        type AcKernel = unsafe fn(&mut u64, &mut i32, &mut *mut u8, &[i16; 64], &HuffTable);
        let mut tiers: Vec<(&str, AcKernel)> = vec![("sse2", encode_ac_x86_64 as AcKernel)];
        if crate::cpu_has!("bmi1") && crate::cpu_has!("lzcnt") {
            tiers.push(("bmi1+lzcnt", encode_ac_x86_64_bmi1_lzcnt as AcKernel));
        }
        if crate::cpu_has!("bmi2") && crate::cpu_has!("bmi1") && crate::cpu_has!("lzcnt") {
            tiers.push((
                "bmi1+lzcnt+bmi2",
                encode_ac_x86_64_bmi1_lzcnt_bmi2 as AcKernel,
            ));
        }
        if tiers.len() == 1 {
            eprintln!(
                "SKIP: this CPU has no BMI1/LZCNT tier; only the SSE2 body exists to compare"
            );
            return;
        }
        eprintln!(
            "tiers exercised: {:?}",
            tiers.iter().map(|(name, _)| *name).collect::<Vec<_>>()
        );

        let mut state: u32 = 0x2545_F491;
        let mut next_u32 = move || -> u32 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };

        let mut blocks: Vec<[i16; 64]> = Vec::new();
        blocks.push([0i16; 64]); // EOB only
        let mut trailing: [i16; 64] = [0i16; 64];
        trailing[63] = -1; // 62 zeros: three ZRLs, then no EOB
        blocks.push(trailing);
        let mut category_10: [i16; 64] = [0i16; 64];
        category_10[1] = 1023;
        category_10[2] = -1023;
        category_10[40] = 512;
        blocks.push(category_10);
        for block_index in 0..600usize {
            let mut block: [i16; 64] = [0i16; 64];
            // Vary density so both the sparse (mostly runs) and dense
            // (mostly symbols) branches of the emit loop are covered.
            let density: u32 = [2, 8, 32, 100][block_index % 4];
            for coefficient in block.iter_mut().skip(1) {
                if next_u32() % 100 < density {
                    let magnitude: i16 = (next_u32() % 1024) as i16;
                    *coefficient = if next_u32() & 1 == 0 {
                        magnitude
                    } else {
                        -magnitude
                    };
                }
            }
            blocks.push(block);
        }

        for (block_index, block) in blocks.iter().enumerate() {
            let mut outputs: Vec<(&str, Vec<u8>)> = Vec::new();
            for (name, kernel) in &tiers {
                let mut writer = BitWriter::new(512);
                // SAFETY: begin_block/end_block bracket exactly one kernel
                // call with no other BitWriter method in between, and the
                // tier was pushed only after its CPU features were detected.
                unsafe {
                    let (mut pb, mut fb, mut buf) = writer.begin_block(512);
                    kernel(&mut pb, &mut fb, &mut buf, block, &ac_table);
                    writer.end_block(pb, fb, buf);
                }
                writer.flush();
                outputs.push((name, writer.data().to_vec()));
            }
            let (baseline_name, baseline_bytes) = &outputs[0];
            for (name, bytes) in &outputs[1..] {
                assert_eq!(
                    bytes, baseline_bytes,
                    "block {block_index}: tier {name} diverged from tier {baseline_name}"
                );
            }
        }
    }
}

/// P4-138 criterion 4: settle the double-free hypothesis by forcing the
/// growth path to unwind, rather than reasoning about it.
///
/// The issue filed the double free as a *static audit* claim and asked for it
/// to be confirmed or refuted under fault injection. These reproduce the
/// unwind for real; run them under Miri and ASan to make the second free
/// observable if it ever returns.
///
/// Gated on `panic = "unwind"`: the wasm32-wasip1 leg builds with
/// `panic = "abort"`, where the panic these tests provoke terminates the
/// module instead of unwinding, so `catch_unwind` never returns and the whole
/// test binary aborts. An abort also never reaches the drop glue, which is
/// what these tests exercise.
///
/// These outlive the defect they were written for. P4-138 originally closed a
/// window in which the allocation had two owners during growth; the buffer is
/// now a plain `Vec<u8>`, so that window cannot be reconstructed at all. What
/// the tests still pin is that growth is *panic-safe*: an unwinding
/// `ensure_capacity` must leave a writer that drops exactly once, which is
/// what a future rewrite reaching for raw ownership again would break.
#[cfg(all(test, panic = "unwind"))]
mod bitwriter_unwind_tests {
    use super::BitWriter;

    /// `pos + additional` overflowing must panic *before* the allocation is
    /// handed to a temporary `Vec`, so no ownership window is ever opened.
    #[test]
    fn capacity_overflow_panics_before_the_ownership_window() {
        let result = std::panic::catch_unwind(|| {
            let mut w: BitWriter = BitWriter::new(16);
            // usize::MAX bytes of headroom cannot be added to any pos.
            w.ensure_capacity(usize::MAX);
        });
        assert!(result.is_err(), "an overflowing request must not succeed");
    }

    /// The original hazard: `reserve` unwinding while the buffer was owned by
    /// both a temporary `Vec` and `self`, so `BitWriter::drop` freed a block
    /// the temporary had already released.
    ///
    /// The buffer is a `Vec<u8>` now, so there is one owner by construction
    /// and `drop` is the `Vec`'s own. This still asserts the observable
    /// property — the panic is survivable and the writer unwinds cleanly.
    /// Under ASan or Miri a regression reports a double free here.
    #[test]
    fn growth_unwinding_leaves_exactly_one_owner() {
        let result = std::panic::catch_unwind(|| {
            let mut w: BitWriter = BitWriter::new(16);
            // Just past `isize::MAX`, which is Vec's own capacity ceiling.
            // That matters: a merely *huge* request (isize::MAX exactly) is
            // handed to the allocator, which aborts the process on failure
            // rather than unwinding, and an abort never reaches drop glue at
            // all. Only the capacity check raises a catchable panic.
            w.ensure_capacity((isize::MAX as usize) + 1);
            // `w` drops here on the unwind path.
        });
        assert!(result.is_err(), "the oversized reserve must unwind");
    }

    /// `ensure_capacity(n)` must leave room for `pos + n` bytes.
    ///
    /// This pins the reason `len` is synced to `pos` before growing. The hot
    /// path writes into the `Vec`'s spare capacity and tracks `pos` itself,
    /// leaving `len` behind, and `Vec::reserve(additional)` is defined
    /// relative to `len` — so growing with a stale `len` of 0 asks for
    /// `additional` bytes total instead of `pos + additional`, and the writes
    /// that follow run past the allocation.
    ///
    /// The numbers are chosen to defeat `Vec`'s amortised growth, which is
    /// what makes the bug invisible in ordinary use: with `pos` near 1000 and
    /// a 10000-byte request, capacity doubling (2048) is far below what is
    /// needed, so a stale `len` yields 10000 where 11000 is required. Removing
    /// the `set_len` line makes this test fail; a plain "did the bytes
    /// survive?" test does **not**, because the underlying `realloc` happens
    /// to preserve the whole block regardless of `len`.
    #[test]
    fn growth_reserves_room_for_everything_already_written() {
        let mut w: BitWriter = BitWriter::new(16);
        for i in 0..1000u32 {
            w.write_bits((i % 255) as u16, 8);
        }
        w.flush();
        let pos: usize = w.data().len();
        assert!(pos >= 900, "expected ~1000 bytes buffered, got {pos}");

        w.ensure_capacity(10_000);
        assert!(
            w.capacity() >= pos + 10_000,
            "capacity {} is short of pos {pos} + 10000",
            w.capacity()
        );
    }

    /// Growth must also preserve everything already encoded.
    ///
    /// Weaker than the capacity test above — today's `realloc` preserves the
    /// block whatever `len` says, so this cannot fail for the `set_len`
    /// reason. It is kept as an end-to-end guard on the stream itself, which
    /// the capacity assertion does not look at.
    ///
    /// 16 bytes of initial capacity against ~4 KiB of output forces several
    /// reallocations, so the bytes being checked span more than one of them.
    #[test]
    fn growth_preserves_bytes_written_before_it() {
        let mut w: BitWriter = BitWriter::new(16);
        let mut expected: Vec<u8> = Vec::new();
        // 0xFF is deliberately excluded: it triggers JPEG byte stuffing, which
        // would make `expected` a different sequence from what was fed in.
        for i in 0..4096u32 {
            let byte: u8 = (i % 255) as u8;
            w.write_bits(byte as u16, 8);
            expected.push(byte);
        }
        w.flush();
        assert_eq!(
            w.data(),
            expected.as_slice(),
            "bytes written before a reallocation must survive it"
        );
    }
}

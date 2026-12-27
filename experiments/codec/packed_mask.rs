        let mut bitmap: u64 = 0;
        let zeros = _mm_setzero_si128();
        let mut t = [0i16; 64];
        // Each unaligned load/store covers eight lanes inside this chunk.
        // Signed saturation preserves zero and keeps every nonzero nonzero.
        for chunk in 0..4 {
            let offset = 16 * chunk;
            let input = coeffs_zigzag.as_ptr().add(offset);
            let output = t.as_mut_ptr().add(offset);
            let low = _mm_loadu_si128(input.cast());
            let high = _mm_loadu_si128(input.add(8).cast());
            _mm_storeu_si128(output.cast(), _mm_add_epi16(low, _mm_cmpgt_epi16(zeros, low)));
            _mm_storeu_si128(output.add(8).cast(), _mm_add_epi16(high, _mm_cmpgt_epi16(zeros, high)));
            let eq = _mm_cmpeq_epi8(_mm_packs_epi16(low, high), zeros);
            bitmap |= (_mm_movemask_epi8(eq) as u64) << offset;
        }
        bitmap = !bitmap & !1;

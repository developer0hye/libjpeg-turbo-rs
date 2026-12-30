//! Compiles work of plain Rust twice: for any x86-64 processor, and for those
//! with BMI1, BMI2, LZCNT and POPCNT.

use crate::simd::BitWork;

/// Does `work`, with these instructions if the processor has them.
#[inline(always)]
pub(crate) fn run<W: BitWork>(work: W) -> W::Output {
    if crate::cpu_has!("bmi1")
        && crate::cpu_has!("bmi2")
        && crate::cpu_has!("lzcnt")
        && crate::cpu_has!("popcnt")
    {
        // SAFETY: the processor has the four features. `run_with_bmi` asks
        // nothing else: it is safe code.
        return unsafe { run_with_bmi(work) };
    }
    run_plain(work)
}

#[inline(never)]
fn run_plain<W: BitWork>(work: W) -> W::Output {
    work.run()
}

#[target_feature(enable = "bmi1,bmi2,lzcnt,popcnt")]
#[inline(never)]
fn run_with_bmi<W: BitWork>(work: W) -> W::Output {
    work.run()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a bit reader does: 64 shifts whose counts depend on the word.
    #[derive(Clone, Copy)]
    struct Shifts(u64);

    impl BitWork for Shifts {
        type Output = (u64, u32);

        #[inline(always)]
        fn run(self) -> (u64, u32) {
            let (mut word, mut bits) = (self.0, 0);
            for _ in 0..64 {
                let count: u32 = (word >> 58) as u32 ^ word.leading_zeros();
                let turned: u64 = word << (count & 63) | word >> (count.wrapping_neg() & 63);
                word = turned ^ (word & word.wrapping_neg());
                bits += count;
            }
            (word, bits)
        }
    }

    #[test]
    fn both_builds_of_a_work_give_the_same() {
        for seed in 0..1000u64 {
            let work = Shifts(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            assert_eq!(run(work), run_plain(work), "seed {seed}");
        }
    }
}

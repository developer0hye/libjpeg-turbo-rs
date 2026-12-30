const BLOCK: usize = 8;

/// The largest number of blocks in one call of `visit`. It bounds how much of
/// the first row can be rescanned if a later row differs, too.
pub(super) const MAX_RUN: usize = 16;

/// Visit grayscale MCUs in scan order: the first one's place, how many lie side
/// by side, and whether these are complete, identical, constant blocks within
/// one restart interval. Only runs of two or more are reported as constant.
pub(super) fn for_each_grayscale_run(
    pixels: &[u8],
    width: usize,
    height: usize,
    restart_interval: u16,
    can_repeat: bool,
    mut visit: impl FnMut(usize, usize, usize, bool),
) {
    let blocks_per_row = width.div_ceil(BLOCK);
    let restart = usize::from(restart_interval);

    for y in (0..height).step_by(BLOCK) {
        let row = &pixels[y * width..(y + 1) * width];
        // On textured photos, one cheap probe every 128 samples usually
        // suffices to send the whole band through the ordinary block loop.
        let probe_runs = can_repeat
            && restart != 1
            && y + BLOCK <= height
            && row
                .chunks_exact(2 * BLOCK)
                .step_by(8)
                .any(|p| p == [p[0]; 2 * BLOCK]);
        if !probe_runs {
            for first in (0..blocks_per_row).step_by(MAX_RUN) {
                let count = (blocks_per_row - first).min(MAX_RUN);
                visit(first * BLOCK, y, count, false);
            }
            continue;
        }
        let first_mcu = (y / BLOCK) * blocks_per_row;
        let mut x = 0;
        while x < width {
            let mut limit = ((width - x) / BLOCK).min(MAX_RUN);
            if restart != 0 {
                limit = limit.min(restart - (first_mcu + x / BLOCK) % restart);
            }
            if limit < 2 {
                // The restart or right edge leaves a single block. The next
                // block may start a run even though this one cannot.
                visit(x, y, 1, false);
                x += BLOCK;
                continue;
            }
            let start = y * width + x;
            let value = [pixels[start]; BLOCK];
            let mut count = limit;
            for dy in 0..BLOCK {
                if count < 2 {
                    break;
                }
                let offset = start + dy * width;
                count = pixels[offset..offset + count * BLOCK]
                    .chunks_exact(BLOCK)
                    .take_while(|block| **block == value)
                    .count();
            }
            if count >= 2 {
                visit(x, y, count, true);
                x += count * BLOCK;
            } else {
                // Amortize unsuccessful probes over the next cache line.
                let end = (x + 64).min(width);
                visit(x, y, (end - x).div_ceil(BLOCK), false);
                x = end;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{for_each_grayscale_run, MAX_RUN};
    use alloc::{vec, vec::Vec};

    #[test]
    fn ordinary_scan_visits_every_block_when_reuse_is_disabled() {
        let pixels = [51; 20 * 8 * 8];
        let mut visits = Vec::new();
        for_each_grayscale_run(&pixels, 20 * 8, 8, 0, false, |x, y, count, is_constant| {
            visits.push((x, y, count, is_constant));
        });
        assert_eq!(visits, [(0, 0, MAX_RUN, false), (128, 0, 4, false)]);
    }

    #[test]
    fn constant_runs_resume_on_the_next_restart() {
        // The second band starts one block before a restart. Its next two
        // blocks can immediately share a transform.
        let (width, height) = (33 * 8, 16);
        let pixels = vec![172; width * height];
        let mut second_band = Vec::new();
        for_each_grayscale_run(
            &pixels,
            width,
            height,
            2,
            true,
            |x, y, count, is_constant| {
                if y == 8 {
                    second_band.push((x, count, is_constant));
                }
            },
        );
        assert_eq!(second_band[0], (0, 1, false));
        assert_eq!(second_band[1], (8, 2, true));
    }

    /// Issue #700: large constant strips should use one transform per run,
    /// including a fresh transform at each predictor reset.
    #[test]
    fn constant_runs_stop_at_restarts_and_partial_blocks() {
        let (width, height) = (99, 9);
        let pixels = vec![153; width * height];
        let mut runs = Vec::new();
        for_each_grayscale_run(&pixels, width, height, 5, true, |x, y, n, is_constant| {
            runs.push((x, y, n, is_constant));
        });
        assert_eq!(
            runs,
            [
                (0, 0, 5, true),
                (40, 0, 5, true),
                (80, 0, 2, true),
                (96, 0, 1, false),
                // The band of one line has no complete block.
                (0, 8, 13, false),
            ]
        );
    }
}

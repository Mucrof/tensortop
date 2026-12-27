//! The window covers the last 64 passes that generated a token. Passes 1 and 40 process a prompt.

use tt_fixtures::{Part, PassRun};

use crate::{NO_PASSES, after, expert, moved};

const STACK: &str = "blk.0.ffn_down_exps.weight";

/// Only pass 10 used expert 7, which was read from disk. It was evicted during pass 12.
#[test]
fn window_covers_last_64_generating_passes() {
    let of_seven = |pass| after("long", 1, pass, &expert(&[STACK], 7));
    // The window starts at pass 10.
    assert_eq!(
        of_seven(74).window,
        PassRun {
            passes: 64,
            used_in: 1,
            unknown_in: 0,
            used_bytes: 4096,
            at_least: false,
            need_bytes: Some(4096),
            traffic: moved(4096, 4096, 4096),
        }
    );
    // The window starts at pass 11.
    assert_eq!(
        of_seven(75).window,
        PassRun {
            passes: 64,
            traffic: moved(0, 0, 4096),
            ..NO_PASSES
        }
    );
    // The window starts at pass 14, after the eviction.
    assert_eq!(of_seven(78).window.traffic, moved(0, 0, 0));
    // The last use is known even if it was before the window.
    assert_eq!(of_seven(80).last_use, Some(10));
}

/// Expert 0 was evicted during pass 10, and pass 14 read it again. Pass `n` uses it if `n % 7` is 0
/// or 2.
#[test]
fn window_counts_uses_and_bytes_separately() {
    let of_zero = |pass| after("long", 1, pass, &expert(&[STACK], 0));
    let seventy_five = of_zero(75);
    // Passes 14, 21, ..., 70 and 16, 23, ..., 72.
    assert_eq!(
        (seventy_five.window.used_in, seventy_five.last_use),
        (9 + 9, Some(72))
    );
    assert_eq!(seventy_five.window.used_bytes, 4096);
    assert_eq!(seventy_five.window.traffic, moved(4096, 4096, 0));
    assert_eq!(of_zero(78).window.traffic, moved(4096, 4096, 0));
    assert_eq!(of_zero(79).window.traffic, moved(0, 0, 0));
    // Passes 21, 28, ..., 77 and 16, 23, ..., 79.
    let eighty = of_zero(80);
    assert_eq!((eighty.window.used_in, eighty.last_use), (9 + 10, Some(79)));
}

/// A row has 128 bytes, the embedding table 64 rows, and an expert one page.
#[test]
fn looked_up_rows_are_capped_at_table_size() {
    let everything = |pass| after("long", 1, pass, &Part::Everything);
    let window = everything(74).window;
    assert_eq!((window.used_bytes, window.need_bytes), (49152, Some(49152)));
    assert_eq!(everything(75).window.used_bytes, 64 * 128 + 7 * 4096 + 8192);
    // Pass 2 used experts 0 and 4.
    assert_eq!(everything(2).window.used_bytes, 128 + 2 * 4096 + 8192);
    // The second prompt: three rows and three experts.
    let prompt = everything(40).prompt;
    assert_eq!(
        (prompt.passes, prompt.used_bytes),
        (1, 3 * 128 + 3 * 4096 + 8192)
    );
    // A prompt pass doesn't change the window.
    assert_eq!(everything(40).window, everything(39).window);
    assert_eq!(everything(39).prompt, NO_PASSES);
}

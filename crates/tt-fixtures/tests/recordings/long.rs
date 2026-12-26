//! A window has the last 64 generating passes. Passes 1 and 40 read a prompt.

use tt_fixtures::{Part, PassRun};

use crate::{NO_PASSES, after, expert, moved};

const STACK: &str = "blk.0.ffn_down_exps.weight";

/// Only pass 10 used expert 7, which came from the disk. It left RAM during pass 12.
#[test]
fn the_window_moves_past_a_pass() {
    let of_seven = |pass| after("long", 1, pass, &expert(&[STACK], 7));
    // From pass 10 on.
    assert_eq!(
        of_seven(74).window,
        PassRun {
            passes: 64,
            used_in: 1,
            unknown_in: 0,
            used_bytes: 4096,
            at_least: false,
            held_bytes: Some(4096),
            traffic: moved(4096, 4096, 4096),
        }
    );
    // From pass 11 on.
    assert_eq!(
        of_seven(75).window,
        PassRun {
            passes: 64,
            traffic: moved(0, 0, 4096),
            ..NO_PASSES
        }
    );
    // From pass 14 on.
    assert_eq!(of_seven(78).window.traffic, moved(0, 0, 0));
    // The window forgets it, the model does not.
    assert_eq!(of_seven(80).last_use, Some(10));
}

/// Expert 0 left RAM during pass 10, and pass 14 read it again. It is used by the passes whose
/// number leaves 0 or 2 when it is divided by 7.
#[test]
fn a_window_counts_passes_and_bytes_apart() {
    let of_zero = |pass| after("long", 1, pass, &expert(&[STACK], 0));
    let seventy_five = of_zero(75);
    // 14, 21 and so on up to 70, and 16, 23 and so on up to 72.
    assert_eq!(
        (seventy_five.window.used_in, seventy_five.last_use),
        (9 + 9, Some(72))
    );
    assert_eq!(seventy_five.window.used_bytes, 4096);
    assert_eq!(seventy_five.window.traffic, moved(4096, 4096, 0));
    assert_eq!(of_zero(78).window.traffic, moved(4096, 4096, 0));
    assert_eq!(of_zero(79).window.traffic, moved(0, 0, 0));
    // 21 to 77, and 16 to 79.
    let eighty = of_zero(80);
    assert_eq!((eighty.window.used_in, eighty.last_use), (9 + 10, Some(79)));
}

/// A row has 128 bytes, the table 64 rows, and an expert one page.
#[test]
fn rows_add_up_until_the_table_is_full() {
    let everything = |pass| after("long", 1, pass, &Part::Everything);
    let window = everything(74).window;
    assert_eq!((window.used_bytes, window.held_bytes), (49152, Some(49152)));
    assert_eq!(everything(75).window.used_bytes, 64 * 128 + 7 * 4096 + 8192);
    // Pass 2 used experts 0 and 4.
    assert_eq!(everything(2).window.used_bytes, 128 + 2 * 4096 + 8192);
    // The second prompt: three rows and three experts.
    let prompt = everything(40).prompt;
    assert_eq!(
        (prompt.passes, prompt.used_bytes),
        (1, 3 * 128 + 3 * 4096 + 8192)
    );
    // A prompt does not end the window.
    assert_eq!(everything(40).window, everything(39).window);
    assert_eq!(everything(39).prompt, NO_PASSES);
}

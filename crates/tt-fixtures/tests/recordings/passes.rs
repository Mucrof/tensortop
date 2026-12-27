//! Passes that share a period, have several, or have none.

use tt_fixtures::{Ended, OfNoPiece, Part, Traffic, Used, Why};

use crate::{after, exactly, expert, in_ram, moved, moved_at_least, pass, tensor};

/// Pass 3 looked up two rows of 256 bytes. In its first period two pages of the table left RAM, in
/// each of the other two one came back.
#[test]
fn a_row_counts_once_in_a_long_pass() {
    let table = after("passes", 1, 3, &tensor("token_embd.weight"));
    assert_eq!(table.used, exactly(2 * 256));
    assert_eq!(table.traffic, moved(2 * 4096, 2 * 256, 2 * 4096));
    assert_eq!(
        pass("passes", 1, 3).ended,
        Ended::Took { ns: 2_000_900_000 }
    );
}

/// Page 24 was read while passes 4 and 5 ran. It belongs to expert 3 of the last layer, which only
/// pass 5 used.
#[test]
fn passes_that_share_a_period_share_its_numbers() {
    assert_eq!(pass("passes", 1, 4).disk_shared_with, [5]);
    assert_eq!(pass("passes", 1, 5).disk_shared_with, [4]);
    let last = expert(&["blk.1.ffn_down_exps.weight"], 3);
    let (four, five) = (after("passes", 1, 4, &last), after("passes", 1, 5, &last));
    assert_eq!((four.used, five.used), (Used::No, exactly(6144)));
    assert_eq!(four.traffic, moved(4096, 4096, 0));
    assert_eq!(five.traffic, moved(4096, 4096, 0));
    // The window has both passes, and the period once.
    assert_eq!(five.window.traffic, moved(4096, 4096, 0));
}

/// Pass 6 has read page 9, and nobody knows whether it used it.
#[test]
fn an_error_leaves_open_what_was_used() {
    assert_eq!(pass("passes", 1, 6).ended, Ended::BrokenOff);
    let stack = after("passes", 1, 6, &tensor("blk.0.ffn_down_exps.weight"));
    assert_eq!(stack.used, Used::Unknown(Why::NotEnded));
    assert_eq!(stack.traffic, moved_at_least(4096, 0, 0));
}

/// Page 7 was in RAM before pass 7 and afterwards, but in between it came from the disk.
#[test]
fn a_page_can_be_read_again() {
    let attention = after("passes", 1, 7, &tensor("blk.0.attn_output.weight"));
    assert_eq!(attention.homes[0], in_ram(4 * 4096, 0));
    assert_eq!(attention.traffic, moved(4096, 4096, 0));
    // Page 28 is read, used, and dropped again. Pages 26 and 27 stay.
    let output = after("passes", 1, 7, &tensor("output.weight"));
    assert_eq!(output.traffic, moved(3 * 4096, 3 * 4096, 4096));
}

/// Pages 10 and 11 left RAM after pass 7. Another program read page 10 twice before pass 8 began,
/// and the engine two pages of something else.
#[test]
fn time_between_passes_belongs_to_none() {
    let seven = pass("passes", 1, 7);
    let between = Traffic {
        read_bytes: 4096,
        used_bytes: 0,
        at_least: false,
        dropped_bytes: 2 * 4096,
        uncertain: true,
        so_far: false,
    };
    assert_eq!(seven.read_afterwards, Some(between));
    let of_none = OfNoPiece {
        again_bytes: 4096,
        other_bytes: 2 * 4096,
        so_far: false,
    };
    assert_eq!(seven.of_no_piece_afterwards, Some(of_none));
    let stack = after("passes", 1, 7, &tensor("blk.0.ffn_down_exps.weight"));
    assert_eq!(stack.traffic, moved(0, 0, 0));
    let three = pass("passes", 1, 3);
    assert_eq!(three.read_afterwards, None);
    assert_eq!(three.of_no_piece_afterwards, None);
}

#[test]
fn without_a_period_nobody_knows_what_was_read() {
    let eight = after("passes", 1, 8, &Part::Everything);
    assert_eq!((eight.traffic, eight.window.traffic), (None, None));
    assert_eq!(pass("passes", 1, 8).read_of_no_piece, None);
}

/// Three pages came twice while pass 3 ran, two in its second period and one in its third. The engine
/// read three pages from swap while passes 4 and 5 ran, a block of another file in the last period
/// of pass 6, and two pages between passes 7 and 8.
#[test]
fn some_bytes_belong_to_no_piece() {
    let of = |number| {
        let read = pass("passes", 1, number).read_of_no_piece.unwrap();
        (read.again_bytes, read.other_bytes)
    };
    assert_eq!(of(3), (3 * 4096, 0));
    assert_eq!((of(4), of(5)), ((0, 3 * 4096), (0, 3 * 4096)));
    assert_eq!((of(6), of(7)), ((0, 512), (0, 0)));
    let ten = OfNoPiece {
        again_bytes: 4096,
        other_bytes: 0,
        so_far: true,
    };
    assert_eq!(pass("passes", 1, 10).read_of_no_piece, Some(ten));
}

/// While pass 9 ran, another program read the file too. Page 9 came, and pages 0 and 13 left. Page 0
/// belongs to no tensor.
#[test]
fn only_what_moved_can_be_uncertain() {
    let nine = |part: &Part| after("passes", 1, 9, part).traffic;
    let uncertain = Traffic {
        read_bytes: 4096,
        used_bytes: 4096,
        at_least: false,
        dropped_bytes: 4096,
        uncertain: true,
        so_far: false,
    };
    assert_eq!(nine(&Part::Everything), Some(uncertain));
    assert_eq!(nine(&tensor("blk.0.ffn_down_exps.weight")), Some(uncertain));
    assert_eq!(nine(&tensor("output.weight")), moved(0, 0, 0));
}

#[test]
fn the_last_pass_still_runs() {
    assert_eq!(pass("passes", 1, 10).ended, Ended::Running);
    let ten = after("passes", 1, 10, &Part::Everything);
    assert_eq!(ten.used, Used::Unknown(Why::NotEnded));
    // It has read page 13, and page 21 has left RAM.
    let so_far = Traffic {
        so_far: true,
        ..moved_at_least(4096, 0, 4096).unwrap()
    };
    assert_eq!(ten.traffic, Some(so_far));
}

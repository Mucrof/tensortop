//! Passes that share an interval, have several of them, or have none.

use tt_fixtures::{Ended, OfNoPiece, Part, Traffic, Used, Why};

use crate::{after, exactly, expert, in_ram, moved, moved_at_least, pass, tensor};

/// Pass 3 looks up two rows of 256 bytes and has three intervals. Two pages of the embedding table
/// are evicted in the first one, and one page is read in each of the others.
#[test]
fn rows_count_once_in_pass_with_several_intervals() {
    let table = after("passes", 1, 3, &tensor("token_embd.weight"));
    assert_eq!(table.used, exactly(2 * 256));
    assert_eq!(table.traffic, moved(2 * 4096, 2 * 256, 2 * 4096));
    assert_eq!(
        pass("passes", 1, 3).ended,
        Ended::Took { ns: 2_000_900_000 }
    );
}

/// Page 24 was read while passes 4 and 5 were running. It belongs to expert 3 of the last layer,
/// which only pass 5 used.
#[test]
fn passes_sharing_an_interval_report_the_same_traffic() {
    assert_eq!(pass("passes", 1, 4).disk_shared_with, [5]);
    assert_eq!(pass("passes", 1, 5).disk_shared_with, [4]);
    let last = expert(&["blk.1.ffn_down_exps.weight"], 3);
    let (four, five) = (after("passes", 1, 4, &last), after("passes", 1, 5, &last));
    assert_eq!((four.used, five.used), (Used::No, exactly(6144)));
    assert_eq!(four.traffic, moved(4096, 4096, 0));
    assert_eq!(five.traffic, moved(4096, 4096, 0));
    // The window contains both passes, but counts their interval only once.
    assert_eq!(five.window.traffic, moved(4096, 4096, 0));
}

/// Pass 6 failed after page 9 had been read, so it's unknown whether it used that page.
#[test]
fn failed_pass_has_unknown_use() {
    assert_eq!(pass("passes", 1, 6).ended, Ended::BrokenOff);
    let stack = after("passes", 1, 6, &tensor("blk.0.ffn_down_exps.weight"));
    assert_eq!(stack.used, Used::Unknown(Why::NotEnded));
    assert_eq!(stack.traffic, moved_at_least(4096, 0, 0));
}

/// Page 7 was in RAM before and after pass 7, but it was evicted and read again while the pass was
/// running.
#[test]
fn page_read_again_within_an_interval_counts_as_read() {
    let attention = after("passes", 1, 7, &tensor("blk.0.attn_output.weight"));
    assert_eq!(attention.homes[0], in_ram(4 * 4096, 0));
    assert_eq!(attention.traffic, moved(4096, 4096, 0));
    // Page 28 is read, used, and evicted again. Pages 26 and 27 stay in RAM.
    let output = after("passes", 1, 7, &tensor("output.weight"));
    assert_eq!(output.traffic, moved(3 * 4096, 3 * 4096, 4096));
}

/// Between passes 7 and 8, pages 10 and 11 were evicted. Another program then read page 10 twice,
/// and the engine read two pages from elsewhere.
#[test]
fn traffic_between_passes_is_reported_separately() {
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
fn traffic_is_unknown_without_an_interval() {
    let eight = after("passes", 1, 8, &Part::Everything);
    assert_eq!((eight.traffic, eight.window.traffic), (None, None));
    assert_eq!(pass("passes", 1, 8).read_of_no_piece, None);
}

/// Three pages were read twice during pass 3: two in its second interval and one in its third. The
/// engine also read three pages from swap during passes 4 and 5, a block of another file in the
/// last interval of pass 6, and two pages between passes 7 and 8.
#[test]
fn repeated_and_foreign_reads_are_not_attributed_to_tensors() {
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

/// Another program also read the file while pass 9 was running. Page 9 was read, and pages 0 and 13
/// were evicted. Page 0 only contains the header.
#[test]
fn only_tensors_with_traffic_are_marked_uncertain() {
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
fn running_pass_has_unknown_use_and_partial_traffic() {
    assert_eq!(pass("passes", 1, 10).ended, Ended::Running);
    let ten = after("passes", 1, 10, &Part::Everything);
    assert_eq!(ten.used, Used::Unknown(Why::NotEnded));
    // So far, page 13 was read and page 21 was evicted.
    let so_far = Traffic {
        so_far: true,
        ..moved_at_least(4096, 0, 4096).unwrap()
    };
    assert_eq!(ten.traffic, Some(so_far));
}

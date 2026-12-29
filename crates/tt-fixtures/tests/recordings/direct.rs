//! An engine that reads the model with direct I/O. An expert has 6,144 bytes, one and a half pages.

use tt_fixtures::{DiskTraffic, Part};

use crate::{NO_BYTES, at_end, at_pass, expert, in_ram, pass, tensor, traffic};

const STACK: &str = "blk.0.ffn_down_exps.weight";

/// Pass 1 reads experts 0 and 1 (pages 9 to 11). Pass 2 needs expert 1 again and expert 3, whose
/// pages 10 and 13 contain halves of two others.
#[test]
fn experts_are_read_again_if_they_are_not_cached() {
    let read = |pass| at_pass("direct", 1, pass, &Part::WholeModel).traffic;
    assert_eq!(read(1), traffic(12288, 12288, 0));
    assert_eq!(read(2), traffic(16384, 12288, 0));
    let read = |number| at_pass("direct", 1, 2, &expert(&[STACK], number)).traffic;
    assert_eq!(read(0), traffic(2048, 0, 0));
    assert_eq!(read(1), traffic(6144, 6144, 0));
}

/// Pass 3 reads pages 12 and 13 through the page cache, and page 14 with direct I/O.
#[test]
fn direct_io_does_not_change_what_is_in_ram() {
    let stack = |pass| at_pass("direct", 1, pass, &tensor(STACK)).locations[0];
    assert_eq!(stack(2), in_ram(0, 24576));
    assert_eq!(stack(3), in_ram(8192, 16384));
    let third = at_pass("direct", 1, 3, &expert(&[STACK], 3));
    assert_eq!(third.locations[0], in_ram(2048, 4096));
    assert_eq!(third.traffic, traffic(6144, 6144, 0));
    // Expert 2 is still cached.
    let fourth = at_pass("direct", 1, 4, &expert(&[STACK], 2));
    assert_eq!(fourth.locations[0], in_ram(6144, 0));
    assert_eq!(fourth.traffic, traffic(0, 0, 0));
}

/// Another process has read the whole file after pass 3.
#[test]
fn direct_io_of_another_process_is_uncertain() {
    let between = pass("direct", 1, 3).traffic_after_pass;
    let all = DiskTraffic {
        uncertain: true,
        ..traffic(2 * 16384 + 24576 + 256, 0, 0).unwrap()
    };
    assert_eq!(between, Some(all));
    let table = at_end("direct", 1, 4, &tensor("token_embd.weight"));
    assert_eq!(table.locations[0], NO_BYTES);
}

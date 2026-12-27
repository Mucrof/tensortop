//! An engine whose first pass was not seen yet, or has just been. In "waiting" the lines list pages 0
//! and 9 to 12 as in RAM, and pages 13 to 15 as dropped.

use tt_fixtures::{Answer, Part, Used};

use crate::{NO_PASSES, NOWHERE, after, at_the_end, expert, in_ram, recording, tensor, unknown};

const STACK: &str = "blk.0.ffn_down_exps.weight";
const ATTENTION: &str = "blk.0.attn_output.weight";

/// Nothing has been used yet, and a tensor counts at the file as long as no list says where it is
/// read.
#[test]
fn before_the_first_pass_only_memory_is_known() {
    let waiting = recording("waiting");
    assert_eq!((waiting.passes.len(), waiting.answers.len()), (0, 0));
    // The table: 8,192 less 4,096. The attention: 8,192 and half of page 9. The stack: the other half
    // of page 9, and pages 10 to 12. The norm was in page 15.
    let in_ram_bytes = 4096 + 10240 + 14336;
    assert_eq!(
        at_the_end("waiting", 1, 0, &Part::Everything),
        Answer {
            model: 1,
            pass: 0,
            part: Part::Everything,
            size_bytes: 59648,
            homes: [
                in_ram(in_ram_bytes, 59648 - in_ram_bytes),
                NOWHERE,
                NOWHERE,
                NOWHERE,
                NOWHERE
            ],
            unnamed_bytes: 59648,
            only_placed_bytes: 0,
            beside_copy_bytes: 0,
            beside_at_least: false,
            used: Used::No,
            traffic: None,
            last_use: None,
            window: NO_PASSES,
            prompt: NO_PASSES,
        }
    );
}

/// In page 5.
fn first_rows() -> Part {
    Part::Bytes {
        tensor: ATTENTION.to_owned(),
        start: 0,
        end: 1024,
    }
}

/// Expert 0 has half of page 9 and all of page 10, expert 3 all of page 14 and half of page 15. The
/// attention could have rows of words, as far as anybody knows.
#[test]
fn which_experts_are_in_ram_is_known_before_any_list() {
    let homes = |part: &Part| at_the_end("waiting", 1, 0, part).homes[0];
    assert_eq!(homes(&expert(&[STACK], 0)), in_ram(6144, 0));
    assert_eq!(homes(&expert(&[STACK], 3)), in_ram(0, 6144));
    assert_eq!(homes(&tensor(ATTENTION)), in_ram(10240, 8192));
    assert_eq!(homes(&first_rows()), unknown(1024));
}

/// A list has named the attention, but the last look came before it. Two of its pages were read and two
/// have left since then.
#[test]
fn what_the_last_look_counted_is_not_taken_for_listed() {
    let homes = |part: &Part| after("attached", 1, 1, part).homes[0];
    // Two of pages 5 to 8, and half of page 9.
    assert_eq!(homes(&tensor(ATTENTION)), in_ram(8192 + 2048, 8192));
    assert_eq!(homes(&first_rows()), unknown(1024));
    // Pages 12 and 13 have left.
    let in_ram_bytes = 2048 + 3 * 4096 + 2048;
    assert_eq!(homes(&tensor(STACK)), in_ram(in_ram_bytes, 2 * 4096));
    // A row, the attention and the norm were only counted. Two experts lie in pages 9, 10, 14 and 15.
    let need = after("attached", 1, 1, &Part::Everything).window.need_bytes;
    assert_eq!(need, Some(256 + 18432 + 256 + 4 * 4096));
}

/// The second look has listed the attention: pages 5, 6 and 9. The list of pass 2 reads two of its rows.
#[test]
fn what_the_last_look_listed_is_known_page_by_page() {
    let of = |part: &Part| after("attached", 1, 2, part);
    let attention = of(&tensor(ATTENTION));
    assert_eq!(attention.homes[0], in_ram(2 * 4096 + 2048, 2 * 4096));
    assert_eq!(of(&first_rows()).homes[0], in_ram(1024, 0));
    // Page 11, which was there, and page 12, which the pass has read.
    assert_eq!(of(&expert(&[STACK], 1)).homes[0], in_ram(6144, 0));
    assert_eq!(attention.prompt.need_bytes, Some(2 * 128));
    // Pass 1 has read all of it: pages 5 to 9.
    assert_eq!(attention.window.need_bytes, Some(5 * 4096));
}
